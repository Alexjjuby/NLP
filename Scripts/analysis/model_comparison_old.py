"""
Model comparison: Perplexity vs CVP vs Human (gold-label Bradley-Terry) scores.

Builds one merged DataFrame with every score per question, then compares the
metrics with rank correlations, bootstrap confidence intervals, pairwise accuracy
on the raw human comparisons, and (if available) results split by gender.

Install:  pip install numpy pandas scipy choix


-------- WORK IN PROGRESS --------

"""

import re

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, mannwhitneyu, pearsonr, spearmanr

# ---------------------------------------------------------------------------
# PATHS -- check these
# ---------------------------------------------------------------------------
HUMAN_CSV = Path("/work/AlexAnders/Data/annotation_data/gold_label_annotations/test_questions.csv")
CVP_CSV = Path("/work/AlexAnders/Data/CVP_data/LLM_sorted/gold_labels_100_cvp_scores.csv")
CVP_SEEDS_CSV = Path("/work/AlexAnders/Data/CVP_data/LLM_sorted/cvp_seeds_used.csv")   # optional
PPL_CSV = Path("/work/AlexAnders/Data/perplexity/perplexity_scores.csv")                # <- set this
# Optional: file with question + gender (+ group) columns, CSV or JSON. None to skip.
META_FILE = Path("/work/AlexAnders/Data/CVP_data/LLM_sorted/tennis_questions_150_CVP.csv")
# Optional: raw pairwise human judgements (for pairwise accuracy + noise ceiling). None to skip.
RESPONSES_DIR = Path("/work/AlexAnders/Gold_labels/results_two_annotators")

OUT_DIR = Path("/work/AlexAnders/Data/model_comparison")
MERGED_CSV = OUT_DIR / "model_comparison_merged.csv"
CORR_CSV = OUT_DIR / "model_comparison_correlations.csv"

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
# Is a higher value "better" (= more like the top human questions)?
# Lower perplexity = more predictable text; flip if your hypothesis is the opposite.
HIGHER_IS_BETTER = {"bt_strength": True, "cvp_score": True, "perplexity": False}
EXCLUDE_CVP_SEEDS = True   # drop questions used as CVP seeds from the comparison
N_BOOT = 5000
SEED = 42
ALPHA = 0.01               # BT regularisation for the per-annotator noise ceiling


# ---------------------------------------------------------------------------
# Loading and merging
# ---------------------------------------------------------------------------
def norm_text(s) -> str:
    """Normalise question text for matching files that have no question_id."""
    s = str(s).replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    return pd.read_csv(path, skipinitialspace=True)


def build_merged() -> pd.DataFrame:
    human = pd.read_csv(HUMAN_CSV, dtype={"question_id": str})
    human = human.rename(columns={"rank": "human_rank_all150"})
    human["key"] = human["question"].map(norm_text)

    cvp = pd.read_csv(CVP_CSV, dtype={"question_id": str}, skipinitialspace=True)
    cvp = cvp[["question_id", "cvp_score"]]

    ppl = pd.read_csv(PPL_CSV, skipinitialspace=True)
    ppl["key"] = ppl["question"].map(norm_text)
    ppl = ppl[["key", "perplexity"]].drop_duplicates("key")

    df = (human.merge(cvp, on="question_id", how="left")
               .merge(ppl, on="key", how="left"))

    # Optional metadata (gender, group, ...) matched on question text.
    if META_FILE is not None and Path(META_FILE).exists():
        meta = read_any(Path(META_FILE))
        meta["key"] = meta["question"].map(norm_text)
        extra = [c for c in meta.columns if c not in ("question", "key", "question_id")
                 and c not in df.columns and not c.lower().startswith("cvp")]
        df = df.merge(meta[["key"] + extra].drop_duplicates("key"), on="key", how="left")
        print(f"Added metadata columns from {Path(META_FILE).name}: {extra}")
    elif META_FILE is not None:
        print(f"NOTE: metadata file not found ({META_FILE}); no gender/group columns")

    # Flag CVP seed questions.
    df["is_cvp_seed"] = False
    if CVP_SEEDS_CSV is not None and Path(CVP_SEEDS_CSV).exists():
        seeds = pd.read_csv(CVP_SEEDS_CSV)
        df["is_cvp_seed"] = df["key"].isin(set(seeds["question"].map(norm_text)))

    # Report anything that did not match.
    for col in ["cvp_score", "perplexity"]:
        miss = df[col].isna()
        if miss.any():
            print(f"WARNING: {miss.sum()} question(s) have no {col}: {df.loc[miss, 'question_id'].tolist()}")

    # Derived columns: log perplexity, ranks (1 = best by that metric), z-scores, rank gaps.
    df["log_perplexity"] = np.log(df["perplexity"])
    for col in ["bt_strength", "cvp_score", "perplexity"]:
        name = {"bt_strength": "human", "cvp_score": "cvp", "perplexity": "ppl"}[col]
        df[f"{name}_rank"] = df[col].rank(ascending=not HIGHER_IS_BETTER[col], method="average")
        src = df["log_perplexity"] if col == "perplexity" else df[col]
        sign = 1 if HIGHER_IS_BETTER[col] else -1
        df[f"{name}_z"] = sign * (src - src.mean()) / src.std(ddof=1)
    df["cvp_rank_diff"] = df["cvp_rank"] - df["human_rank"]   # + = CVP ranks it worse than humans
    df["ppl_rank_diff"] = df["ppl_rank"] - df["human_rank"]

    first = ["question_id", "question"]
    meta_cols = [c for c in ["gender", "group"] if c in df.columns]
    score_cols = ["bt_strength", "bt_se", "cvp_score", "perplexity", "log_perplexity",
                  "human_rank", "cvp_rank", "ppl_rank", "cvp_rank_diff", "ppl_rank_diff",
                  "human_z", "cvp_z", "ppl_z", "is_cvp_seed"]
    rest = [c for c in df.columns if c not in first + meta_cols + score_cols + ["key"]]
    return df[first + meta_cols + score_cols + rest].sort_values("human_rank").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
PAIRS = [("bt_strength", "cvp_score"), ("bt_strength", "log_perplexity"), ("cvp_score", "log_perplexity")]


def corr_table(df: pd.DataFrame, label: str, n_boot=N_BOOT) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows, boots = [], {}
    n = len(df)
    for a, b in PAIRS:
        x, y = df[a].to_numpy(), df[b].to_numpy()
        bs = np.array([spearmanr(x[i], y[i])[0] for i in (rng.integers(0, n, n) for _ in range(n_boot))])
        boots[(a, b)] = bs
        rows.append({
            "subset": label, "n": n, "pair": f"{a} vs {b}",
            "spearman": spearmanr(x, y)[0], "spearman_p": spearmanr(x, y)[1],
            "spearman_ci95_low": np.nanpercentile(bs, 2.5),
            "spearman_ci95_high": np.nanpercentile(bs, 97.5),
            "kendall": kendalltau(x, y)[0], "pearson": pearsonr(x, y)[0],
        })
    return pd.DataFrame(rows), boots


def load_comparisons():
    if RESPONSES_DIR is None or not Path(RESPONSES_DIR).exists():
        return None
    files = sorted(Path(RESPONSES_DIR).glob("responses_*_round*.csv"))
    if not files:
        return None
    r = pd.concat((pd.read_csv(f, dtype=str) for f in files), ignore_index=True)
    r["loser_id"] = np.where(r["winner_id"] == r["left_id"], r["right_id"], r["left_id"])
    return r


def pairwise_accuracy(comps, score: pd.Series, higher_is_better: bool):
    s = score if higher_is_better else -score
    w, l = comps["winner_id"].map(s), comps["loser_id"].map(s)
    ok = w.notna() & l.notna()
    hits = np.where(w[ok] > l[ok], 1.0, np.where(w[ok] == l[ok], 0.5, 0.0))
    return hits.mean(), int(ok.sum())


def noise_ceiling(comps, ids):
    import choix
    idx = {q: i for i, q in enumerate(ids)}
    fits = {}
    for name, g in comps.groupby("annotator"):
        data = [(idx[w], idx[l]) for w, l in zip(g["winner_id"], g["loser_id"]) if w in idx and l in idx]
        if data:
            fits[name] = choix.opt_pairwise(len(ids), data, alpha=ALPHA)
    if len(fits) != 2:
        return None
    (a, fa), (b, fb) = fits.items()
    return a, b, spearmanr(fa, fb)[0]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = build_merged()
    merged.to_csv(MERGED_CSV, index=False)
    print(f"\nMerged table: {len(merged)} questions -> {MERGED_CSV}")

    ev = merged.dropna(subset=["bt_strength", "cvp_score", "perplexity"])
    if EXCLUDE_CVP_SEEDS and ev["is_cvp_seed"].any():
        print(f"Excluding {ev['is_cvp_seed'].sum()} CVP seed question(s) from the comparison")
        ev = ev[~ev["is_cvp_seed"]]
    print(f"Questions used in the comparison: {len(ev)}\n")

    # 1) Correlations, all questions
    tables = []
    t_all, boots = corr_table(ev, "all")
    tables.append(t_all)

    # 2) Does CVP or perplexity agree better with humans? (|rho| since directions may differ)
    diff = np.abs(boots[PAIRS[0]]) - np.abs(boots[PAIRS[1]])
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    p_diff = 2 * min(np.nanmean(diff <= 0), np.nanmean(diff >= 0))

    # 3) Split by gender (correlations within each group + metric differences between groups)
    gender_tests = []
    if "gender" in ev.columns and ev["gender"].notna().any():
        for g, sub in ev.groupby("gender"):
            if len(sub) >= 10:
                tables.append(corr_table(sub, f"gender={g}")[0])
        groups = [s for _, s in ev.groupby("gender")]
        if len(groups) == 2:
            (g1, s1), (g2, s2) = list(ev.groupby("gender"))
            for col in ["bt_strength", "cvp_score", "perplexity"]:
                u, p = mannwhitneyu(s1[col], s2[col])
                gender_tests.append({"metric": col, f"median_{g1}": s1[col].median(),
                                     f"median_{g2}": s2[col].median(), "mannwhitney_U": u, "p": p})

    corr = pd.concat(tables, ignore_index=True)
    corr.to_csv(CORR_CSV, index=False)
    print("Correlations (Spearman CI from bootstrap over questions):")
    print(corr.round(3).to_string(index=False), "\n")
    print(f"|rho(human, CVP)| - |rho(human, perplexity)| = {np.nanmean(diff):.3f} "
          f"[95% CI {lo:.3f}, {hi:.3f}], bootstrap p = {p_diff:.3f}\n")

    if gender_tests:
        print("Metric differences between genders (Mann-Whitney U):")
        print(pd.DataFrame(gender_tests).round(4).to_string(index=False), "\n")

    # 4) Pairwise accuracy + noise ceiling on the raw human judgements
    comps = load_comparisons()
    if comps is not None:
        ids = set(ev["question_id"])
        comps = comps[comps["winner_id"].isin(ids) & comps["loser_id"].isin(ids)]
        s = ev.set_index("question_id")
        print(f"Pairwise accuracy on {len(comps)} human comparisons between these questions (chance = 50%):")
        for col in ["cvp_score", "perplexity", "bt_strength"]:
            acc, n = pairwise_accuracy(comps, s[col], HIGHER_IS_BETTER[col])
            note = "  (fitted on these data; upper reference)" if col == "bt_strength" else ""
            print(f"  {col:<12} {acc:.1%}{note}")
        ceil = noise_ceiling(comps, sorted(ids))
        if ceil:
            print(f"\nNoise ceiling: Spearman between {ceil[0]}'s and {ceil[1]}'s BT rankings = {ceil[2]:.3f}")
    else:
        print("NOTE: raw human comparisons not found; skipped pairwise accuracy and noise ceiling")

    print(f"\nWrote {MERGED_CSV.name} and {CORR_CSV.name} to {OUT_DIR}")
    return merged


if __name__ == "__main__":
    merged_df = main()