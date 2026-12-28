"""Score each question in a JSON list with an already trained KenLM model."""
import argparse
import csv
import json
import re
from pathlib import Path

import kenlm


def tokenize(text):
    """Use the same word tokenization as the original tennis bigram script."""
    text = text.lower().replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def score_questions(input_path, model_path):
    with input_path.open(encoding="utf-8-sig") as file:
        entries = json.load(file)
    if not isinstance(entries, list):
        raise ValueError("Expected a JSON list of objects with a 'question' field.")

    model = kenlm.Model(str(model_path))
    scores = []
    for number, entry in enumerate(entries, start=1):
        question = entry.get("question") if isinstance(entry, dict) else None
        if not isinstance(question, str):
            raise ValueError(f"Entry {number} needs a text field named 'question'.")
        tokens = tokenize(question)
        if not tokens:
            raise ValueError(f"The question in entry {number} contains no words or numbers.")
        scores.append((question, model.perplexity(tokens)))

    output_path = input_path.with_name(f"{input_path.stem}_perplexity.csv")
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["question", "perplexity"])
        writer.writerows(scores)
    print(f"Saved {len(scores)} question scores to {output_path}")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=folder / "tennis_questions_150.json")
    parser.add_argument("--model", type=Path, default=folder / "tennis_bigram.arpa")
    args = parser.parse_args()
    score_questions(args.input, args.model)
