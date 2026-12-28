#!/usr/bin/env python3
"""Collect journalist questions from verified post-match singles player interviews.

Python 3.9+ and lxml: python3 -m pip install lxml
Run: python3 scrape_asap_tennis.py --workers 8
Speed is capped by the shared --delay (seconds between request starts, all workers
combined), not by --workers alone. Lower --delay for more throughput; raise it if the
site starts answering 429/503.
Only scored singles matchups with one matching player speaking are eligible.
Use --help for CSV export, a small trial run, and optional player-list filtering.
"""

import argparse
import csv
import json
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Lock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import Request, urlopen

from lxml import html


BASE = "https://www.asapsports.com/"
NON_TOURNAMENTS = {
    "press conferences",
    "international tennis hall of fame induction ceremony",
    "international tennis hall of fame",
    "davis cup media conference",
}
BLOCKS = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "hr", "tr"}
QUESTION = re.compile(r"^Q\.\s*")
BOLD_STYLE = re.compile(r"(?:^|;)\s*font-weight\s*:\s*(?:bold(?:er)?|[6-9]00)\b", re.I)


# ASAP's singles scorecards use e.g. "S. WAWRINKA/N. Djokovic". Doubles
# scorecards commonly join partners with a hyphen, which also occurs in surnames.
LETTER = r"[^\W\d_]"
WORD = rf"{LETTER}+(?:[-'’]{LETTER}+)*"
COMPETITOR = re.compile(rf"(?P<initials>(?:{LETTER}\.[- ]?)+)\s*(?P<family>{WORD}(?: {WORD})*)")
SET = r"\d{1,2}\s*-\s*\d{1,2}(?:\s*\(\d{1,2}\))?"
SCORE = re.compile(rf"{SET}(?:(?:\s*,\s*|\s+){SET})*(?:[ ,;]*(?:\(?ret(?:ired)?\.?\)?))?\.?", re.I)
NON_SINGLES_HEADING = re.compile(r"\b(doubles|coach(?:es)?|umpire|referee|tournament director)\b", re.I)
STAFF_ADDRESS = re.compile(r"^\s*(?:coach|captain|commissioner|tournament director)\s*[,!]", re.I)
MODERATORS = {"moderator", "themoderator", "interpreter", "theinterpreter", "translator", "thetranslator"}
# Keep old unfiltered interview rows separate. Historic listings can be reused.
SINGLES_TABLE = "singles_interviews_v1"
# Interviews kept queued per worker. Results are consumed in archive order, so a
# window deeper than --workers stops one slow page from idling the other workers.
LOOKAHEAD = 4


def clean(text):
    return " ".join(text.replace("Â\xa0", " ").split())


def decode_page(raw, charset="utf-8"):
    # The archive mixes UTF-8 text with individual Windows-1252 bytes.
    page = raw.decode(charset, errors="surrogateescape")
    return re.sub(r"[\udc80-\udcff]+",
                  lambda m: m[0].encode("ascii", "surrogateescape").decode("cp1252", "replace"),
                  page)


def linked_pages(doc, target, year):
    """Follow just one expected level: year -> tournament -> day -> interview."""
    links = {}
    for a in doc.xpath("//a[@href]"):
        parts = urlsplit(urljoin(BASE, a.get("href")))
        if parts.hostname not in {"www.asapsports.com", "asapsports.com"}:
            continue
        if parts.path != "/" + target:
            continue
        query = parse_qs(parts.query)
        label = clean(a.text_content())
        if not label:
            continue
        if target == "show_interview.php":
            value = query.get("id", [""])[0]
            if not re.fullmatch(r"[0-9]+", value):
                continue
            url = BASE + target + "?id=" + value
        else:
            if query.get("category") != ["7"] or label.casefold() in NON_TOURNAMENTS:
                continue
            if target == "show_events.php" and query.get("year") != [str(year)]:
                continue
            if target == "show_event.php" and not query.get("date", [""])[0].startswith(f"{year}-"):
                continue
            # Keep the site's original query encoding (including legacy event titles).
            url = BASE + target + "?" + parts.query
        links[url] = label
    if not links:
        raise ValueError(f"No {target} links on the expected tennis archive page")
    return list(links.items())


def text_tokens(node, bold=False):
    """Yield visible text with its bold status and explicit HTML line breaks."""
    if not isinstance(node.tag, str) or node.tag in {"script", "style"}:
        return
    if node.tag in BLOCKS:
        yield None
    bold = bold or node.tag in {"b", "strong"} or bool(BOLD_STYLE.search(node.get("style", "")))
    if node.text:
        yield bold, node.text
    for child in node:
        yield from text_tokens(child, bold)
        if child.tail:
            yield bold, child.tail
    if node.tag in BLOCKS:
        yield None


def transcript_lines(cell):
    line = []
    for token in text_tokens(cell):
        if token is not None:
            line.append(token)
        elif line:
            yield line
            line = []
    if line:
        yield line


def questions_from(cell, names):
    # Older pages use <b>Q. </b><b>question</b><br>. Newer pages use <p>.
    # Keeping track of formatting also covers bold text split across inline tags.
    questions = []
    current = None
    speaker_labels = tuple(name.upper() + ":" for name in [*names, "THE MODERATOR", "MODERATOR"])
    for line in transcript_lines(cell):
        if not clean("".join(text for _, text in line)):
            continue
        bold_prefix = []
        for bold, text in line:
            if not bold and clean(text):
                break
            bold_prefix.append(text)
        phrase = clean("".join(bold_prefix))
        has_plain_tail = len(bold_prefix) < len(line)
        if not phrase or phrase.upper().startswith(speaker_labels) or phrase.startswith("FastScripts"):
            current = None
            continue
        marker = QUESTION.match(phrase)
        if marker:
            current = []
            questions.append(current)
            phrase = phrase[marker.end():]
        if current is not None and phrase:
            current.append(phrase)
        if has_plain_tail:
            current = None
    return [" ".join(parts) for parts in questions if parts]


def name_key(text):
    """Compare names across diacritics, spaces, apostrophes, and hyphen variants."""
    folded = unicodedata.normalize("NFKD", text.casefold()).translate(str.maketrans("łøđı", "lodi"))
    return "".join(ch for ch in folded if ch.isalpha())


def is_competitor(player, side):
    # Compare both the complete family name and the given-name initial(s).
    # Trying each split handles "Alex de Minaur" and "Roberto Bautista Agut".
    initials = name_key(side["initials"])
    family = name_key(side["family"])
    words = player.split()
    for cut in range(1, len(words)):
        if name_key(" ".join(words[cut:])) != family:
            continue
        given = re.findall(LETTER + "+", " ".join(words[:cut]))
        if given:
            letters = "".join(name_key(word[0]) for word in given)
            if initials in {letters, letters[:1]}:
                return True
    return False


def singles_exclusion(cell, names):
    """Return a reason to skip, or None when the speaker is a singles competitor."""
    if len(names) != 1:
        return "multiple interviewees"
    player = names[0]
    player_key = name_key(player)
    lines = [clean("".join(text for _, text in line)) for line in transcript_lines(cell)]
    # Only use a scorecard printed above the conversation. A question or answer
    # quoting a different result must never qualify an interview.
    header, speakers = [], set()
    started = False
    past_name = False
    player_answered = False
    saw_question = False
    for line in lines:
        if not line:
            continue
        if not past_name:
            past_name = line == player
            continue
        if QUESTION.match(line):
            started = saw_question = True
            continue
        label, colon, speech = line.partition(":")
        # A speaker label is a short name at the start of a turn. "Mixed Zone"
        # and a player's comments about their coach/doubles are not role labels.
        if colon and len(label) <= 65 and re.fullmatch(r"[\w .’'\-]+", label):
            speaker = name_key(label)
            if speaker in MODERATORS and STAFF_ADDRESS.match(speech):
                return "interviewee addressed in a staff role"
            words = label.split()
            named_turn = started and len(words) >= 2 and all(
                word[0].isupper() or word in {"de", "del", "van", "von", "der", "di", "da"}
                for word in words
            )
            if speaker in MODERATORS or speaker == player_key or label.isupper() or named_turn:
                started = True
                if speaker not in MODERATORS:
                    speakers.add(speaker)
                if speaker == player_key and saw_question:
                    player_answered = True
        if not started:
            header.append(line.translate(str.maketrans("–—‑−", "----")))

    if any(NON_SINGLES_HEADING.search(line) for line in header):
        return "doubles or staff heading"
    cards = [(i, line) for i, line in enumerate(header) if "/" in line]
    if len(cards) != 1:
        return "missing or ambiguous match heading"
    at, card = cards[0]
    # The score may follow on the same line or the next nonempty line.
    parts = re.split(r"\s+(?=\d{1,2}\s*-)", card, maxsplit=1)
    matchup = parts[0]
    following = header[at + 1] if at + 1 < len(header) else ""
    score = parts[1] if len(parts) == 2 else following
    if re.search(r"\band\b", matchup, re.I):
        return "multiple competitors on one side"
    sides = [COMPETITOR.fullmatch(side.strip()) for side in matchup.split("/")]
    if len(sides) != 2 or not all(sides) or not SCORE.fullmatch(score):
        return "unverified singles scorecard"
    if sum(is_competitor(player, side) for side in sides) != 1:
        return "interviewee does not uniquely match a competitor"
    if not player_answered or speakers != {player_key}:
        return "unverified or shared respondent"
    return None


def parse_interview(doc, url):
    headings = doc.xpath("//h1/a[contains(@href, 'show_events.php')]")
    if len(headings) != 1:
        raise ValueError("Missing or ambiguous tournament heading")
    heading = headings[0]
    query = parse_qs(urlsplit(heading.get("href")).query)
    if query.get("category") != ["7"]:
        raise ValueError("Interview is outside the tennis archive")
    cell = heading.xpath("ancestor::td[1]")[0]
    dates = cell.xpath(".//h2")
    names = [clean(a.text_content()) for a in cell.xpath(".//h3/a[contains(@href, 'show_player.php')]")]
    if len(dates) != 1 or not names or not all(names):
        raise ValueError("Missing interview date or interviewee name")
    reason = singles_exclusion(cell, names)
    if reason:
        return {"excluded": reason}
    date = datetime.strptime(clean(dates[0].text_content()), "%B %d, %Y").date()
    return {
        "player": names[0],
        "date": date.isoformat(),
        "tournament": clean(heading.text_content()),
        "source_url": url,
        "questions": questions_from(cell, names),
    }


def retry_wait(value, attempt):
    seconds = 2 ** (attempt + 1)
    if value:
        try:
            return max(seconds, int(value))
        except ValueError:
            try:
                return max(seconds, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return seconds


class PageError(Exception):
    """A page could not be fetched or parsed after the configured retries."""


class RequestPacer:
    """Apply one request-start interval and one backoff deadline to all workers."""

    def __init__(self, delay):
        self.delay = delay
        self.condition = Condition()
        self.next_request = 0.0
        self.stopped = False

    def wait_turn(self):
        with self.condition:
            while not self.stopped:
                now = time.monotonic()
                remaining = self.next_request - now
                if remaining <= 0:
                    self.next_request = now + self.delay
                    return
                self.condition.wait(remaining)
            raise CancelledError()

    def postpone(self, seconds):
        with self.condition:
            self.next_request = max(self.next_request, time.monotonic() + seconds)

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()


class Archive:
    """Cache parsed results only. Refresh archive listings after 24 hours."""

    def __init__(self, db, delay):
        self.db = db
        self.pacer = RequestPacer(delay)
        self.db_lock = Lock()
        # Listing pages are now fetched by worker threads too, so counters need a lock.
        self.stats_lock = Lock()
        self.errors = 0
        self.fetched = 0
        self.exclusions = Counter()
        for table in ("pages", SINGLES_TABLE):
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {table} (url TEXT PRIMARY KEY, saved REAL, data TEXT)")

    def get(self, url, parse, listing=False):
        table = "pages" if listing else SINGLES_TABLE
        with self.db_lock:
            cached = self.db.execute(f"SELECT saved, data FROM {table} WHERE url=?", (url,)).fetchone()
        if cached and (not listing or time.time() - cached[0] < 86400):
            return json.loads(cached[1])
        request = Request(url, headers={"User-Agent": "AsapTennisResearch/1.0"})
        for attempt in range(4):
            self.pacer.wait_turn()
            try:
                with urlopen(request, timeout=30) as response:
                    raw = response.read()
                    charset = response.headers.get_content_charset() or "utf-8"
                data = parse(html.fromstring(decode_page(raw, charset)))
                encoded = json.dumps(data, ensure_ascii=False)
                with self.db_lock, self.db:
                    self.db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?,?,?)",
                                    (url, time.time(), encoded))
                with self.stats_lock:
                    self.fetched += 1
                return data
            except HTTPError as exc:
                error = str(exc)
                exc.close()
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
                pause = retry_wait(exc.headers.get("Retry-After"), attempt)
            except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
                error, pause = str(exc), retry_wait(None, attempt)
            except (ValueError, html.etree.ParserError) as exc:
                error = str(exc)
                break
            # Honor a server cooldown even when this particular page runs out of retries.
            self.pacer.postpone(pause)
        raise PageError(f"FAILED {url} ({error})")

    def report_failure(self, error):
        with self.stats_lock:
            print(error, file=sys.stderr)
            self.errors += 1

    def links(self, url, target, year):
        try:
            return self.get(url, lambda doc: linked_pages(doc, target, year), listing=True)
        except PageError as exc:
            self.report_failure(exc)
            return []

    def interview(self, url):
        return self.get(url, lambda doc: parse_interview(doc, url))


_DONE = object()


def ordered_map(pool, func, items, ahead):
    """Yield (item, func(item)) in input order, running up to `ahead` calls concurrently.

    `items` is consumed lazily, so a --limit trial run never crawls the whole archive.
    Only the calling thread submits work, so tasks never wait on tasks and the pool
    cannot deadlock. collect() cancels whatever is still queued when it finishes.
    """
    items = iter(items)
    pending = deque()
    while True:
        while len(pending) < ahead:
            item = next(items, _DONE)
            if item is _DONE:
                break
            pending.append((item, pool.submit(func, item)))
        if not pending:
            return
        item, task = pending.popleft()
        yield item, task.result()


def interview_urls(archive, pool, args):
    """Walk year -> tournament -> day -> interview, fetching each level concurrently.

    Every level is a lazy, order-preserving pipeline, so the interview URLs come out
    in exactly the same order as a plain nested loop would produce them.
    """
    ahead = max(1, args.workers if args.limit is None else min(args.workers, args.limit))

    def events():
        matched = False
        for year in range(args.start_year, args.end_year + 1):
            year_url = BASE + f"show_year.php?category=7&year={year}"
            for event_url, title in archive.links(year_url, "show_events.php", year):
                if args.tournament and title.casefold() != args.tournament.casefold():
                    continue
                matched = True
                yield year, title, event_url
        if args.tournament and not matched and not archive.errors:
            raise ValueError(f"No tournament named {args.tournament!r} in the selected years")

    def event_days(event):
        year, _, event_url = event
        return archive.links(event_url, "show_event.php", year)

    def days():
        for (year, title, event_url), day_links in ordered_map(pool, event_days, events(), ahead):
            for day_url, _ in day_links:
                yield year, title, event_url, day_url

    def day_interviews(day):
        year, _, _, day_url = day
        return archive.links(day_url, "show_interview.php", year)

    visited = set()
    current_event = None
    for (year, title, event_url, _), links in ordered_map(pool, day_interviews, days(), ahead):
        if event_url != current_event:
            current_event = event_url
            print(f"{year} | {title}", file=sys.stderr, flush=True)
        for url, _ in links:
            if url not in visited:
                visited.add(url)
                yield url


def eligible(row, url, archive, args, roster):
    if "excluded" in row:
        archive.exclusions[row["excluded"]] += 1
        return False
    if not args.start_year <= int(row["date"][:4]) <= args.end_year:
        return False
    if roster is not None and row["player"].casefold() not in roster:
        return False
    if not row["questions"]:
        print(f"No bold Q. prompts | {url}", file=sys.stderr)
        return False
    return True


def collect(archive, args, roster):
    selected = {}
    pending = deque()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        urls = interview_urls(archive, pool, args)
        try:
            while args.limit is None or len(selected) < args.limit:
                # Keep several tasks queued per worker. Results are consumed in
                # archive order, so one slow or retrying page would otherwise leave
                # the other workers idle. The window shrinks near --limit: never
                # discover another page if the pending interviews could already
                # satisfy the request.
                window = args.workers * LOOKAHEAD
                if args.limit:
                    window = min(window, args.limit - len(selected))
                while len(pending) < window:
                    url = next(urls, None)
                    if url is None:
                        break
                    pending.append((url, pool.submit(archive.interview, url)))
                if not pending:
                    break
                # Each task checkpoints its result immediately. Consuming the
                # futures in archive order keeps the exports deterministic.
                url, task = pending.popleft()
                try:
                    row = task.result()
                except PageError as exc:
                    archive.report_failure(exc)
                    continue
                if eligible(row, url, archive, args, roster):
                    interview_id = parse_qs(urlsplit(url).query)["id"][0]
                    selected[interview_id] = url
        finally:
            # Wake workers blocked on the pacer and drop everything not yet started
            # (interview and listing tasks alike). Running requests finish normally.
            archive.pacer.stop()
            pool.shutdown(wait=False, cancel_futures=True)
    return selected


def export(db, selected, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    is_csv = path.suffix.lower() == ".csv"
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as out:
        temp = Path(out.name)
        try:
            if is_csv:
                writer = csv.writer(out)
                writer.writerow(["interview_id", "player", "date", "tournament", "source_url", "question_number", "question"])
            else:
                out.write("{")
            for i, (interview_id, url) in enumerate(selected.items()):
                data, = db.execute(f"SELECT data FROM {SINGLES_TABLE} WHERE url=?", (url,)).fetchone()
                row = json.loads(data)
                total += len(row["questions"])
                if is_csv:
                    for n, question in enumerate(row["questions"], 1):
                        writer.writerow([interview_id, row["player"], row["date"], row["tournament"], url, n, question])
                else:
                    block = json.dumps(row, ensure_ascii=False, indent=2).replace("\n", "\n  ")
                    out.write((",\n" if i else "\n") + "  " + json.dumps(interview_id) + ": " + block)
            if not is_csv:
                out.write("\n}\n")
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--tournament", help="exact archive title, case-insensitive, e.g. 'U.S. OPEN' in 2016")
    parser.add_argument("--limit", type=int, help="stop after this many qualifying interviews")
    parser.add_argument("--output", type=Path, default=Path("tennis_questions.json"), help="output .json or .csv")
    parser.add_argument("--cache", type=Path, default=Path("asap_tennis_cache.sqlite3"), help="resume database")
    parser.add_argument("--workers", type=int, default=8, help="maximum concurrent page downloads (default 8)")
    parser.add_argument("--delay", type=float, default=0.25,
                        help="minimum seconds between request starts, shared by all workers (default 0.25). "
                             "This is the overall speed limit: throughput is roughly "
                             "min(workers / page latency, 1 / delay) pages per second")
    parser.add_argument("--players-file", type=Path,
                        help="optional subset of verified singles players, one archive name per line")
    args = parser.parse_args()
    if not 2016 <= args.start_year <= args.end_year <= 2026:
        parser.error("Choose an inclusive year range within 2016–2026")
    if args.output.suffix.lower() not in {".json", ".csv"}:
        parser.error("--output must end in .json or .csv")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not 0 <= args.delay < float("inf"):
        parser.error("--delay must be finite and nonnegative")
    if args.output.resolve() == args.cache.resolve():
        parser.error("--cache and --output must be different files")
    roster = None
    if args.players_file:
        roster = {clean(line).casefold() for line in args.players_file.read_text(encoding="utf-8-sig").splitlines() if clean(line)}
        if not roster:
            parser.error("--players-file is empty")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.cache, check_same_thread=False)
    try:
        archive = Archive(db, args.delay)
        started = time.monotonic()
        selected = collect(archive, args, roster)
        elapsed = time.monotonic() - started
        path = args.output
        if archive.errors:
            path = path.with_name(path.stem + ".partial" + path.suffix)
        total = export(db, selected, path)
        for reason, count in archive.exclusions.most_common():
            print(f"Skipped {count:,} | {reason}", file=sys.stderr)
        print(f"{len(selected):,} interviews | {total:,} questions | {path}", file=sys.stderr)
        print(f"{archive.fetched:,} pages downloaded in {elapsed:,.0f}s "
              f"({archive.fetched / max(elapsed, 1e-9):.1f} pages/s)", file=sys.stderr)
        if archive.errors:
            print(f"{archive.errors} failed pages. Rerun the same command to retry.", file=sys.stderr)
        return int(bool(archive.errors))
    finally:
        db.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Stopped. Rerun the same command to resume from the cache.")
    except (OSError, ValueError, sqlite3.Error) as error:
        sys.exit(str(error))
