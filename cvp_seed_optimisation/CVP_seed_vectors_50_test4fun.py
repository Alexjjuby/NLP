"""
CVP seed-size optimisation: repeated stratified cross-validation, corrected
statistical tests and plots, to choose how many seed questions to use.

Outputs (written to OUT_DIR):
  cvp_seed_per_fold.csv     Spearman rho for every fold x seed size
  cvp_seed_summary.csv      mean, corrected 95% CI, SD, min, max per seed size
  cvp_seed_pairwise.csv     every pair of seed sizes: mean difference, corrected t-test, Holm p
  cvp_seed_optimisation.png the three-panel figure
"""

# ===========================================================================
# 1. CPU SETUP: must run BEFORE torch / sentence_transformers / turftopic load
# ===========================================================================
import os

MAX_THREADS = None  # set a number to force it; None = use what the job is allowed


def available_cpus() -> int:
    """CPUs this job may actually use (respects container/cgroup CPU quotas)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = None
    try:  # cgroup v2
        q, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            quota = int(q) / int(period)
    except (OSError, ValueError):
        try:  # cgroup v1
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0:
                quota = q / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, max(1, int(quota)))
    return max(1, n)


N_CPUS = MAX_THREADS or available_cpus()
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = str(N_CPUS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ===========================================================================
# 2. PACKAGES
# ===========================================================================
import inspect
import itertools
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed on the server
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import RepeatedStratifiedKFold
from turftopic import ConceptVectorProjection

torch.set_num_threads(N_CPUS)

# ===========================================================================
# 3. SETTINGS
# ===========================================================================
DATA_PATH = "Data/annotation_data/CVP_annotations/cvp_bradley_terry_ranking_pooled_choix.csv"
OUT_DIR = Path("cvp_seed_optimisation")
N_SPLITS = 5          # folds per repetition
N_REPEATS = 10        # repetitions with different shuffles -> 50 fold results
SEED_SIZES = list(range(10, 51, 5))
N_STRATA = 10         # rank bins used to stratify the folds
RANDOM_STATE = 42
ALPHA = 0.05

# Assumes rank 1 = MOST tennis-related (on-court) and a higher bt_score = more on-court.
# If your ranking runs the other way, set this to False.
RANK_1_IS_ON_COURT = True

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# 4. EMBEDDING MODEL: load once, cache every question's embedding
# ===========================================================================
class CachedEncoder:
    """Wraps a SentenceTransformer so each unique text is embedded only once.
    CVP then re-uses embeddings across all folds and seed sizes, so the 450
    CVP fits take seconds instead of re-encoding the same questions each time."""

    def __init__(self, model):
        self.model = model
        self.cache = {}

    def encode(self, sentences, **kwargs):
        single = isinstance(sentences, str)
        sentences = [sentences] if single else list(sentences)
        missing = list(dict.fromkeys(s for s in sentences if s not in self.cache))
        if missing:
            kwargs = {k: v for k, v in kwargs.items() if k not in ("convert_to_tensor", "convert_to_numpy")}
            vecs = np.asarray(self.model.encode(missing, convert_to_numpy=True, **kwargs))
            self.cache.update(zip(missing, vecs))
        out = np.vstack([self.cache[s] for s in sentences])
        return out[0] if single else out

    def __getattr__(self, name):  # anything else behaves like the real model
        return getattr(self.model, name)


default_encoder = inspect.signature(ConceptVectorProjection).parameters["encoder"].default
ENCODER_NAME = default_encoder if isinstance(default_encoder, str) else "all-MiniLM-L6-v2"
print(f"Using {N_CPUS} CPU thread(s); encoder: {ENCODER_NAME}", flush=True)
encoder = CachedEncoder(SentenceTransformer(ENCODER_NAME, device="cpu"))

# ===========================================================================
# 5. DATA
# ===========================================================================
data = pd.read_csv(DATA_PATH).reset_index(drop=True)
encoder.encode(data["question"].tolist(), show_progress_bar=False)  # embed everything once
strata = pd.qcut(data["rank"], q=N_STRATA, labels=False)

# ===========================================================================
# 6. REPEATED STRATIFIED CROSS-VALIDATION
# ===========================================================================
cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
records = []
n_train = n_test = None
start = time.time()

for fold_id, (train_idx, val_idx) in enumerate(cv.split(data, strata)):
    train = data.iloc[train_idx].sort_values("rank", ascending=RANK_1_IS_ON_COURT)
    questions = train["question"].tolist()
    val = data.iloc[val_idx]
    val_questions = val["question"].tolist()
    n_train, n_test = len(train_idx), len(val_idx)

    if 2 * max(SEED_SIZES) > n_train:
        raise ValueError(f"Largest seed size ({max(SEED_SIZES)}) needs {2 * max(SEED_SIZES)} "
                         f"training questions, but folds only have {n_train}.")

    for n in SEED_SIZES:
        cvp = ConceptVectorProjection(seeds=(questions[:n], questions[-n:]), encoder=encoder)
        scores = np.asarray(cvp.transform(val_questions)).ravel()
        rho = stats.spearmanr(scores, val["bt_score"]).statistic
        records.append({"repeat": fold_id // N_SPLITS + 1, "fold": fold_id % N_SPLITS + 1,
                        "fold_id": fold_id, "n_seeds": n, "rho": rho})

    print(f"Repeat {fold_id // N_SPLITS + 1}/{N_REPEATS}, fold {fold_id % N_SPLITS + 1}/{N_SPLITS} "
          f"done ({time.time() - start:.0f}s)", flush=True)

per_fold = pd.DataFrame(records)
per_fold.to_csv(OUT_DIR / "cvp_seed_per_fold.csv", index=False)
wide = per_fold.pivot(index="fold_id", columns="n_seeds", values="rho")  # 50 x 9

if wide.values.mean() < 0:
    print("\nWARNING: correlations are negative on average. The seed direction is probably "
          "flipped; check RANK_1_IS_ON_COURT and what a high bt_score means.\n")

# ===========================================================================
# 7. STATISTICS
# Folds in repeated CV share training data, so the naive t-test is too optimistic.
# Nadeau & Bengio (2003) corrected resampled t-test inflates the variance by
# (1/J + n_test/n_train), where J = number of fold results.
# ===========================================================================
J = len(wide)
correction = 1 / J + n_test / n_train
t_crit = stats.t.ppf(1 - ALPHA / 2, df=J - 1)


def corrected_se(x):
    return np.sqrt(correction * np.var(x, ddof=1))


def corrected_ttest(diff):
    se = corrected_se(diff)
    t = diff.mean() / se if se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return t, p, se


def holm(pvals):
    pvals = np.asarray(pvals)
    order = np.argsort(pvals)
    adj = np.empty_like(pvals)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


# --- Summary per seed size --------------------------------------------------
summary = pd.DataFrame({
    "n_seeds": SEED_SIZES,
    "mean_rho": [wide[n].mean() for n in SEED_SIZES],
    "corrected_se": [corrected_se(wide[n]) for n in SEED_SIZES],
    "sd_across_folds": [wide[n].std() for n in SEED_SIZES],
    "min_rho": [wide[n].min() for n in SEED_SIZES],
    "p10_rho": [wide[n].quantile(0.10) for n in SEED_SIZES],
    "max_rho": [wide[n].max() for n in SEED_SIZES],
})
summary["ci_low"] = summary["mean_rho"] - t_crit * summary["corrected_se"]
summary["ci_high"] = summary["mean_rho"] + t_crit * summary["corrected_se"]

# --- All pairwise comparisons -----------------------------------------------
pairs = []
for a, b in itertools.combinations(SEED_SIZES, 2):
    diff = wide[b] - wide[a]
    t, p, se = corrected_ttest(diff)
    pairs.append({"larger_n": b, "smaller_n": a, "mean_diff": diff.mean(),
                  "ci_low": diff.mean() - t_crit * se, "ci_high": diff.mean() + t_crit * se,
                  "folds_larger_better": int((diff > 0).sum()), "t": t, "p": p})
pairwise = pd.DataFrame(pairs)
pairwise["p_holm"] = holm(pairwise["p"])
pairwise["significant"] = pairwise["p_holm"] < ALPHA
pairwise.to_csv(OUT_DIR / "cvp_seed_pairwise.csv", index=False)

# --- Decision rule: one-standard-error rule ---------------------------------
# Pick the SMALLEST seed size whose mean is within one corrected SE of the best
# mean: it performs as well as the best within the noise, with the fewest seeds.
best = summary.loc[summary["mean_rho"].idxmax()]
threshold = best["mean_rho"] - best["corrected_se"]
recommended = int(summary.loc[summary["mean_rho"] >= threshold, "n_seeds"].min())
most_stable = int(summary.loc[summary["sd_across_folds"].idxmin(), "n_seeds"])

summary["within_1se_of_best"] = summary["mean_rho"] >= threshold
summary.to_csv(OUT_DIR / "cvp_seed_summary.csv", index=False)

# ===========================================================================
# 8. REPORT
# ===========================================================================
pd.set_option("display.width", 140)
print("\n=== Summary per seed size (corrected 95% CI) ===")
print(summary.round(3).to_string(index=False))

print(f"\n=== Pairwise comparisons: {int(pairwise['significant'].sum())} of {len(pairwise)} "
      f"significant after Holm correction (alpha = {ALPHA}) ===")
sig = pairwise[pairwise["significant"]]
print(sig.round(4).to_string(index=False) if len(sig) else "None: no seed size differs reliably from another.")

print("\n=== Recommendation ===")
print(f"Highest mean:            n = {int(best['n_seeds'])} (rho = {best['mean_rho']:.3f})")
print(f"One-SE threshold:        rho >= {threshold:.3f}")
print(f"Recommended (1-SE rule): n = {recommended}  <- fewest seeds performing as well as the best")
print(f"Most stable (lowest SD): n = {most_stable}")
print(f"({J} fold results; train = {n_train}, validation = {n_test} questions per fold; "
      f"total time {time.time() - start:.0f}s)")

# ===========================================================================
# 9. FIGURE
# ===========================================================================
BLUE, BLUE_DARK, ORANGE = "#257de0", "#1b64be", "#e76624"
INK, INK_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#efefef"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.25, 1, 1.1]},
                         constrained_layout=True)
x = np.array(SEED_SIZES)

# --- A: mean with corrected CI, every fold result behind it --------------------
ax = axes[0]
rng = np.random.default_rng(0)
for n in SEED_SIZES:
    ax.scatter(n + rng.uniform(-1.1, 1.1, J), wide[n], s=9, color="#b3b3b3", alpha=0.6,
               linewidths=0, zorder=1)
ax.fill_between(x, summary["ci_low"], summary["ci_high"], color=BLUE, alpha=0.15, linewidth=0, zorder=2)
ax.plot(x, summary["mean_rho"], color=BLUE, linewidth=2, marker="o", markersize=7,
        markeredgecolor="white", markeredgewidth=2, zorder=3)
ax.axhline(threshold, color=INK_2, linestyle="--", linewidth=1, zorder=2)
ax.text(x[0] - 1.5, threshold, " best − 1 SE", va="bottom", ha="left", color=INK_2, fontsize=9)
rec_mean = summary.loc[summary["n_seeds"] == recommended, "mean_rho"].item()
ax.scatter([recommended], [rec_mean], s=170, facecolors="none", edgecolors=ORANGE, linewidths=2, zorder=4)
ax.annotate(f"Recommended: n = {recommended}", (recommended, rec_mean), xytext=(0, 26),
            textcoords="offset points", ha="center", color=INK, fontsize=9.5, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=INK_2, lw=1))
ax.set_title("A  Agreement with human ratings")
ax.set_xlabel("Seeds per pole (n)")
ax.set_ylabel("Spearman ρ with Bradley–Terry score")
ax.set_xticks(x)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.text(0, -0.17, f"Line: mean of {J} folds; band: corrected 95% CI; grey dots: individual folds",
        transform=ax.transAxes, fontsize=8.5, color=INK_2)

# --- B: stability -------------------------------------------------------------
ax = axes[1]
ax.bar(x, summary["sd_across_folds"], width=3.2, color=BLUE, edgecolor="white", linewidth=2)
for xi, sd in zip(x, summary["sd_across_folds"]):
    if xi in (most_stable, recommended):
        ax.text(xi, sd, f"{sd:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_title("B  Stability across folds (lower is better)")
ax.set_xlabel("Seeds per pole (n)")
ax.set_ylabel("SD of Spearman ρ across folds")
ax.set_xticks(x)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)

# --- C: pairwise differences --------------------------------------------------
ax = axes[2]
k = len(SEED_SIZES)
diff_mat = np.full((k, k), np.nan)
sig_mat = np.zeros((k, k), dtype=bool)
for _, r in pairwise.iterrows():
    i, j = SEED_SIZES.index(r["larger_n"]), SEED_SIZES.index(r["smaller_n"])
    diff_mat[i, j] = r["mean_diff"]       # lower triangle: row (larger n) minus column (smaller n)
    sig_mat[i, j] = r["significant"]
diff_mat, sig_mat = diff_mat[1:, :-1], sig_mat[1:, :-1]   # drop the empty top row / right column
row_labels, col_labels = SEED_SIZES[1:], SEED_SIZES[:-1]
k = k - 1
lim = max(np.nanmax(np.abs(diff_mat)), 1e-3)
cmap = LinearSegmentedColormap.from_list("div", [ORANGE, NEUTRAL, BLUE_DARK])
cmap.set_bad("white")
im = ax.imshow(np.ma.masked_invalid(diff_mat), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
for i in range(k):
    for j in range(k):
        if not np.isnan(diff_mat[i, j]):
            label = f"{diff_mat[i, j]:+.3f}".replace("0.", ".") + ("*" if sig_mat[i, j] else "")
            ax.text(j, i, label, ha="center", va="center", fontsize=7.5,
                    color="white" if abs(diff_mat[i, j]) > 0.6 * lim else INK)
ax.set_xticks(range(k), col_labels)
ax.set_yticks(range(k), row_labels)
ax.set_xlabel("Smaller n")
ax.set_ylabel("Larger n")
ax.set_title("C  Δρ (row − column)")
for side in ("left", "bottom"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Mean difference in ρ (blue: larger n better)", color=INK_2)
cbar.outline.set_visible(False)
ax.text(0, -0.17, "* significant after Holm correction (corrected resampled t-test)",
        transform=ax.transAxes, fontsize=8.5, color=INK_2)

fig.suptitle(f"How many CVP seed questions?  {N_REPEATS}×{N_SPLITS}-fold repeated stratified CV",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.savefig(OUT_DIR / "cvp_seed_optimisation.png", dpi=200, facecolor="white")
print(f"\nSaved results and figure to {OUT_DIR.resolve()}")