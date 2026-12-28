"""Two-annotator tennis study. Keep the same JSON and this script for all rounds.

    1. Go into folder where experiment script is (Gold_labels)

        cd AlexAnders/Annotation
    
    2. Run one of these commands based on what experiment is being conducted:

        python run_experiment.py Anders 1 --questions tennis_questions_150.json
        python run_experiment.py Alex 1 --questions tennis_questions_150.json
        ....
        Replace 1 with 2 or 3 for the later rounds.
        
        -------------------------------------------------------------------------------------------
        python run_experiment.py Anders 1 --questions ../CVP_creation/tennis_questions_150_CVP.json
        python run_experiment.py Alex 1 --questions ../CVP_creation/tennis_questions_150_CVP.json
        ....
        Replace 1 with 2 or 3 for the later rounds. Add --terminal for text input.
    
    3. The results will be saved inside directory "Gold_labels" - both the GL but also CVP (consider moving).
    
"""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results_two_annotators"
NAMES = ("Alex", "Anders")
PROMPT = "Which question focuses more directly on the player’s performance, tactics, or preparation?"
FIELDS = ["annotator", "round", "trial", "pair_id", "left_id", "right_id", "chosen_side", "winner_id"]


def load_questions(path):
    if path is None:
        folders = [HERE, HERE / "Gold_labels", HERE.parent / "Gold_labels"]
        names = ["tennis_questions_150.json", "tennis_questions_150_CVP.json"]
        path = next((d / n for d in folders for n in names if (d / n).is_file()), None)
    if path is None:
        raise ValueError("Supply the JSON path with --questions path/to/tennis_questions_150.json")

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list) or len(data) != 150:
        raise ValueError("Expected a list of 150 questions.")
    questions = {}
    for i, row in enumerate(data, 1):
        text = row.get("question") if isinstance(row, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing question text in entry {i}.")
        questions[f"Q{i:03}"] = text
    return questions


def make_schedule(questions):
    # A fixed seed gives both computers the same assignments, even after restarting.
    rng = random.Random(20261216)
    ids = list(questions)
    rng.shuffle(ids)
    shared = list(zip(ids[::2], ids[1::2]))
    used = {frozenset(pair) for pair in shared}
    schedule = {("Alex", 1): shared, ("Anders", 1): [(b, a) for a, b in shared]}

    for name in NAMES:
        # A shuffled circle links all 150 items. Alternating edges give two
        # complete rounds, with each item once on the left and once on the right.
        while True:
            rng.shuffle(ids)
            circle = list(zip(ids, ids[1:] + ids[:1]))
            pairs = {frozenset(pair) for pair in circle}
            if used.isdisjoint(pairs):
                break
        used.update(pairs)
        schedule[name, 2] = circle[::2]
        schedule[name, 3] = circle[1::2]

    for trials in schedule.values():
        rng.shuffle(trials)
    return schedule


def pair_id(left, right):
    return "_".join(sorted((left, right)))


def result_path(name, number):
    return RESULTS / f"responses_{name}_round{number}.csv"


def read_votes(name, number, trials):
    path = result_path(name, number)
    if not path.exists():
        return {}
    votes = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            if i >= len(trials) or row.get("chosen_side") not in ("left", "right"):
                raise ValueError(f"Check the response at row {i + 2} in {path}.")
            left, right = trials[i]
            key = pair_id(left, right)
            winner = left if row["chosen_side"] == "left" else right
            expected = [name, str(number), str(i + 1), key, left, right, row["chosen_side"], winner]
            if [row.get(k) for k in FIELDS] != expected:
                raise ValueError(f"Response row {i + 2} does not match the schedule in {path}.")
            votes[key] = winner
    return votes


def report_agreement(schedule):
    alex, anders = [read_votes(name, 1, schedule[name, 1]) for name in NAMES]
    if len(alex) != 75 or len(anders) != 75:
        raise ValueError(f"Complete round 1 first. Alex: {len(alex)}/75, Anders: {len(anders)}/75.")
    matches = sum(alex[key] == anders[key] for key in alex)
    print(f"Round 1 agreement: {matches}/75 pairs ({matches / 75:.1%})")


def terminal_choice(progress, left, right):
    print(f"\n{progress}\n{PROMPT}\n\n1. {left}\n\n2. {right}\n")
    choices = {"1": "left", "2": "right", "q": "quit"}
    while True:
        answer = input("Choose 1 or 2, or q to pause: ").strip().lower()
        if answer in choices:
            return choices[answer]


def make_window():
    import tkinter as tk

    root = tk.Tk()
    root.title("Tennis interview questions")
    root.geometry("1000x600")
    root.minsize(900, 560)
    root.configure(bg="white")
    root.columnconfigure((0, 1), weight=1, uniform="cards")
    root.rowconfigure(2, weight=1)
    tk.Label(root, text=PROMPT, font=("Georgia", -30, "bold"), wraplength=840,
             bg="white", fg="black").grid(row=0, columnspan=2, padx=20, pady=(22, 8))
    progress = tk.Label(root, bg="white", fg="#555555", font=("Helvetica", -16))
    progress.grid(row=1, columnspan=2)
    response = tk.StringVar(root)
    root.protocol("WM_DELETE_WINDOW", lambda: response.set("quit"))
    last_click = float("-inf")

    def choose(side):
        nonlocal last_click
        if monotonic() - last_click >= 0.45:
            last_click = monotonic()
            response.set(side)

    cards = []
    for column, side in enumerate(("left", "right")):
        card = tk.Label(root, bg="#FFDF63", fg="black", font=("Helvetica", -22, "bold"),
                        wraplength=365, padx=15, pady=12, cursor="hand2")
        card.grid(row=2, column=column, sticky="nsew", padx=18, pady=22)
        card.bind("<Button-1>", lambda event, s=side: choose(s))
        cards.append(card)

    def ask(label, left, right):
        progress.config(text=label)
        cards[0].config(text=left)
        cards[1].config(text=right)
        root.wait_variable(response)
        return response.get()

    return root, ask


def run_round(name, number, questions, trials, terminal):
    path = result_path(name, number)
    completed = len(read_votes(name, number, trials))
    if completed == len(trials):
        print(f"Round already complete. Saved in {path}")
        return
    if not terminal and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print("Using terminal input because this session has no graphical display.")
        terminal = True
    window, ask = (None, terminal_choice) if terminal else make_window()
    try:
        with path.open("a", encoding="utf-8", newline="") as file:
            if os.name == "posix":
                import fcntl
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError(f"{name} already has round {number} open.") from None
                completed = len(read_votes(name, number, trials))
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(FIELDS)
            for i, (left, right) in enumerate(trials[completed:], completed + 1):
                label = f"{name}   ·   Round {number} of 3   ·   Pair {i} of 75"
                side = ask(label, questions[left], questions[right])
                if side == "quit":
                    print(f"Paused after {i - 1} choices. Repeat the command to resume.")
                    return
                winner = left if side == "left" else right
                writer.writerow([name, number, i, pair_id(left, right), left, right, side, winner])
                file.flush()
        print(f"Round complete. Saved in {path}")
    finally:
        if window is not None:
            window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=[*NAMES, "agreement"])
    parser.add_argument("round", type=int, nargs="?", choices=[1, 2, 3])
    parser.add_argument("--questions", type=Path, help="Path to the 150-question JSON file")
    parser.add_argument("--terminal", action="store_true", help="Choose 1 or 2 in a text-only terminal")
    args = parser.parse_args()
    if args.name in NAMES and args.round is None:
        parser.error("Choose round 1, 2 or 3 after the annotator's name.")
    if args.name == "agreement" and args.round is not None:
        parser.error("Use agreement on its own to compare the shared first round.")

    questions = load_questions(args.questions)
    schedule = make_schedule(questions)
    RESULTS.mkdir(exist_ok=True)
    # Save the ID mapping for later joins and catch changes in question order.
    mapping = RESULTS / "question_ids.csv"
    expected = [["question_id", "question"]] + [[key, text] for key, text in questions.items()]
    if mapping.exists():
        with mapping.open(encoding="utf-8-sig", newline="") as file:
            if list(csv.reader(file)) != expected:
                raise ValueError("The question texts or order changed. Restore the original JSON to continue.")
    else:
        # Publish only a complete mapping if both annotators start at the same time.
        with NamedTemporaryFile("w", dir=RESULTS, encoding="utf-8", newline="", delete=False) as file:
            csv.writer(file).writerows(expected)
        Path(file.name).replace(mapping)

    if args.name == "agreement":
        report_agreement(schedule)
    else:
        run_round(args.name, args.round, questions, schedule[args.name, args.round], args.terminal)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
