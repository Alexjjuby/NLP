"""
Bradley-Terry ranking of questions from pairwise annotator judgements, using choix.

Reads every responses_<annotator>_round<k>.csv in DATA_DIR, fits a
Bradley-Terry model with choix, and writes an ordered ranking with strengths,
uncertainty and win counts.

Model:  P(i beats j) = exp(theta_i) / (exp(theta_i) + exp(theta_j))

Install:  pip install choix numpy pandas
"""

from pathlib import Path

import choix
import numpy as np
import pandas as pd

DATA_DIR = Path("/work/AlexAnders/Data/annotation_data/gold_label_annotations")
OUT_DIR = Path("/work/AlexAnders/Data/annotation_data/gold_label_annotations")  

# Regularisation strength. Must be > 0: it keeps estimates finite for questions
# that won (or lost) every comparison and makes the model identifiable.
ALPHA = 0.01


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    questions = pd.read_csv(data_dir / "question_ids.csv", dtype=str)

    files = sorted(data_dir.glob("responses_*_round*.csv"))
    if not files:
        raise FileNotFoundError(f"No responses_*_round*.csv files in {data_dir}")

    responses = pd.concat(
        (pd.read_csv(f, dtype={"left_id": str, "right_id": str, "winner_id": str}) for f in files),
        ignore_index=True,
    )

    # The loser is whichever of the two shown questions did not win.
    responses["loser_id"] = np.where(
        responses["winner_id"] == responses["left_id"],
        responses["right_id"],
        responses["left_id"],
    )

    print(f"Loaded {len(files)} response files, {len(responses)} comparisons")
    print(responses.groupby(["annotator", "round"]).size().rename("n_comparisons").to_string(), "\n")
    return questions, responses


# ---------------------------------------------------------------------------
# Bradley-Terry fit with choix
# ---------------------------------------------------------------------------
def fit_bradley_terry(winners, losers, items, alpha=ALPHA):
    """Return (theta, se) as pandas Series indexed by question_id.

    theta: regularised maximum-likelihood strengths from choix.opt_pairwise
           (mean is ~0 because of the L2 penalty).
    se:    posterior standard deviations from choix.ep_pairwise
           (approximate Bayesian inference, same regularisation).
    """
    idx = {q: i for i, q in enumerate(items)}
    data = [(idx[w], idx[l]) for w, l in zip(winners, losers)]  # (winner, loser) tuples
    n = len(items)

    theta = choix.opt_pairwise(n, data, alpha=alpha)

    _, cov = choix.ep_pairwise(n, data, alpha=alpha)
    # Centre the covariance (P cov P, P = I - 11'/n) so the uncertainty matches the
    # mean-centred theta; otherwise it is dominated by the unidentified overall level.
    P = np.eye(n) - np.ones((n, n)) / n
    se = np.sqrt(np.clip(np.diag(P @ cov @ P), 0, None))

    return pd.Series(theta, index=items), pd.Series(se, index=items)



# ---------------------------------------------------------------------------
# Table creation
# ---------------------------------------------------------------------------

def rank_table(responses, questions, alpha=ALPHA):
    items = questions["question_id"].tolist()
    theta, se = fit_bradley_terry(responses["winner_id"], responses["loser_id"], items, alpha)

    wins = responses["winner_id"].value_counts()
    losses = responses["loser_id"].value_counts()

    out = questions.set_index("question_id").copy()
    out["bt_strength"] = theta                      # log-strength (theta)
    out["bt_se"] = se
    out["ci95_low"] = theta - 1.96 * se
    out["ci95_high"] = theta + 1.96 * se
    out["bt_score"] = np.exp(theta)                 # strength on the original BT scale
    out["wins"] = wins.reindex(out.index, fill_value=0)
    out["losses"] = losses.reindex(out.index, fill_value=0)
    out["n_comparisons"] = out["wins"] + out["losses"]
    out["win_rate"] = out["wins"] / out["n_comparisons"].replace(0, np.nan)

    out = out.sort_values("bt_strength", ascending=False)
    out.insert(0, "rank", np.arange(1, len(out) + 1))

    return out.reset_index()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    questions, responses = load_data(DATA_DIR)

    # 1) Pooled ranking over both annotators and all rounds (the gold ranking).
    pooled = rank_table(responses, questions)
    pooled.to_csv(OUT_DIR / "bradley_terry_ranking_pooled_choix.csv", index=False)
    print("Top 10 (pooled):")
    print(pooled[["rank", "question_id", "bt_strength", "bt_se", "wins", "losses"]]
          .head(10).to_string(index=False), "\n")

    print(f"\nWrote results to {OUT_DIR}")


if __name__ == "__main__":
    main()