"""
Stratified train/test split of the gold-label questions.

Questions are sorted by human Bradley-Terry strength and cut into N_TRAIN
consecutive blocks (blocks of 3 for 150 questions). One question per block is
drawn at random for train, the rest go to test. Both sets therefore span the
full range from best to worst question, and the split is reproducible.

Install:  pip install numpy pandas scipy
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

IN_CSV = Path("/work/AlexAnders/Data/annotation_data/gold_label_annotations/"
              "gl_bradley_terry_ranking_pooled_choix.csv")
OUT_DIR = IN_CSV.parent

N_TRAIN = 50
SEED = 42


def stratified_split(df: pd.DataFrame, n_train: int, seed: int):
    rng = np.random.default_rng(seed)
    ordered = df.sort_values("bt_strength", ascending=False).reset_index(drop=True)
    blocks = np.array_split(np.arange(len(ordered)), n_train)   # n_train blocks of ~equal size
    train_idx = [rng.choice(b) for b in blocks]                 # one per block
    is_train = ordered.index.isin(train_idx)
    return ordered[is_train].copy(), ordered[~is_train].copy()


def main():
    df = pd.read_csv(IN_CSV, dtype={"question_id": str})

    train, test = stratified_split(df, N_TRAIN, SEED)
    assert set(train["question_id"]).isdisjoint(test["question_id"])
    assert len(train) + len(test) == len(df)

    train.to_csv(OUT_DIR / "train_questions.csv", index=False)
    test.to_csv(OUT_DIR / "test_questions.csv", index=False)

    # Also one file with a split column, handy for merging with other scores.
    split = pd.concat([train.assign(split="train"), test.assign(split="test")])
    split[["question_id", "split"]].sort_values("question_id").to_csv(
        OUT_DIR / "question_split.csv", index=False)

    # Check that the two sets look alike.
    summary = pd.DataFrame({
        "train": train["bt_strength"].describe(),
        "test": test["bt_strength"].describe(),
    }).round(3)
    print("\nbt_strength by split:")
    print(summary.to_string())
    ks = ks_2samp(train["bt_strength"], test["bt_strength"])
    print(f"\nKS test train vs test: D = {ks.statistic:.3f}")
    print(f"\nWrote train_questions.csv ({len(train)}), test_questions.csv ({len(test)}) "
          f"and question_split.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()