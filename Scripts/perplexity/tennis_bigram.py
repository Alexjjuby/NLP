"""Reconstruct the tennis commentary bigram model from Fu et al. (2016).

Train with the KenLM lmplz executable:
    python tennis_bigram.py train text_commentaries.json
Score the Cornell interviews with the Python packages kenlm and scipy:
    python tennis_bigram.py score questions_matchinfo.json

Source data and paper: https://www.cs.cornell.edu/~liye/tennis.html
"""
import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory


def tokenize(text):
    """Lowercase, keep words/numbers and internal apostrophes, drop punctuation."""
    text = text.lower().replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def train_bigram(commentaries, lmplz="lmplz", model_path="tennis_bigram.arpa"):
    with open(commentaries, encoding="utf-8") as file:
        updates = json.load(file)  # Cornell releases this as a list of dictionaries.
    counts = Counter(update["gender"] for update in updates)
    print("Training updates by player gender:", dict(counts))
    if counts != {"F": 1981, "M": 1981}:
        print("Your file differs from the original release (1,981 F and 1,981 M).")

    model_path = Path(model_path)
    corpus = model_path.with_name("commentary_sentences.txt")
    lines = 0
    with corpus.open("w", encoding="utf-8") as file:
        for update in updates:
            for sentence in re.split(r"[.!?]+", update["commentary"]):
                line = tokenize(sentence)
                if line:
                    print(line, file=file)
                    lines += 1
    print(f"Wrote {lines:,} tokenized sentences to {corpus}.", flush=True)

    # Train one pooled model. KenLM adds the sentence boundaries internally.
    with TemporaryDirectory(dir=model_path.parent) as tmp:
        arpa = Path(tmp) / "model.arpa"
        subprocess.run(
            [str(lmplz), "-o", "2", "-S", "128M", "--interpolate_unigrams", "1",
             "--text", str(corpus), "--arpa", str(arpa)],
            check=True,
        )
        arpa.replace(model_path)
    print(f"Fitted model: {model_path}")


def questions_in_turn(turn):
    """Yield the text of each question-ending sentence, omitting declaratives."""
    for fragment, ending in re.findall(r"([^.!?]+)([.!?]+)", turn):
        if "?" in ending and tokenize(fragment):
            yield fragment.strip() + "?"


def compare_groups(label, groups):
    from scipy.stats import mannwhitneyu

    print(f"\n{label}")
    for gender in ("M", "F"):
        scores = groups[gender]
        print(f"{gender}: n={len(scores):,}, mean={mean(scores):.2f}, median={median(scores):.2f}")
    test = mannwhitneyu(groups["M"], groups["F"], alternative="two-sided", method="asymptotic")
    print(f"Two-sided Mann–Whitney U={test.statistic:g}, p={test.pvalue:.6g}")


def score_interviews(interviews_path, model_path="tennis_bigram.arpa", output="question_scores.csv"):
    import kenlm

    model = kenlm.Model(str(model_path))
    with open(interviews_path, encoding="utf-8") as file:
        interviews = json.load(file)  # Dictionary keyed by interview ID.

    by_gender = defaultdict(list)
    by_player = defaultdict(list)
    turns = 0
    with open(output, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["interview_id", "turn_index", "question_index", "player", "gender",
                         "question", "n_tokens", "n_oov", "perplexity"])
        for interview_id, interview in interviews.items():
            gender, player = interview["gender"], interview["player"]
            for turn_index, turn in enumerate(interview["questions"]):
                turns += 1
                for question_index, question in enumerate(questions_in_turn(turn)):
                    sentence = tokenize(question)
                    words = sentence.split()
                    pp = model.perplexity(sentence)
                    oov = sum(word not in model for word in words)
                    writer.writerow([interview_id, turn_index, question_index, player, gender,
                                     question, len(words), oov, pp])
                    by_gender[gender].append(pp)
                    by_player[gender, player].append(pp)

    print(f"Read {len(interviews):,} interviews and {turns:,} reporter turns. Saved {output}.")
    compare_groups("Individual questions", by_gender)
    player_means = defaultdict(list)
    for (gender, player), scores in by_player.items():
        if len(scores) >= 10:
            player_means[gender].append(mean(scores))
    compare_groups("One mean per player with at least 10 questions", player_means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train")
    train.add_argument("commentaries", type=Path)
    train.add_argument("--lmplz", default="lmplz", help="Path to the KenLM trainer.")
    train.add_argument("--model", default="tennis_bigram.arpa")
    score = actions.add_parser("score")
    score.add_argument("interviews", type=Path)
    score.add_argument("--model", default="tennis_bigram.arpa")
    score.add_argument("--output", default="question_scores.csv")
    args = parser.parse_args()
    if args.action == "train":
        train_bigram(args.commentaries, args.lmplz, args.model)
    else:
        score_interviews(args.interviews, args.model, args.output)
