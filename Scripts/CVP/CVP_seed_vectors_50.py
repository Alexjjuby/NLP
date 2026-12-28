# ---------------------------------------------------------------------------
# CPU SETUP: must run BEFORE torch / sentence_transformers / turftopic are imported,
# otherwise the thread settings are ignored.
# ---------------------------------------------------------------------------
import os

# Set to a number (e.g. 4) to force the thread count; None = detect automatically.
MAX_THREADS = None


def available_cpus() -> int:
    """CPUs this job may actually use. Containers (e.g. UCloud) can see far more
    cores than they are allowed to use (cgroup CPU quota). Using every visible core
    then makes torch extremely slow, so take the smaller of the two."""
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
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # avoids tokenizer thread deadlocks

# ---------------------------------------------------------------------------
# PACKAGES (only now, after the thread settings above)
# ---------------------------------------------------------------------------
import inspect
import time

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedKFold
from turftopic import ConceptVectorProjection

torch.set_num_threads(N_CPUS)
torch.set_num_interop_threads(1)  # fine for small batches; avoids extra competing threads


default_encoder = inspect.signature(ConceptVectorProjection).parameters["encoder"].default

# Uses the same model ConceptVectorProjection would load by default
ENCODER_NAME = default_encoder if isinstance(default_encoder, str) else "all-MiniLM-L6-v2"

print(f"Using {N_CPUS} CPU thread(s), encoder: {ENCODER_NAME}", flush=True)
encoder = SentenceTransformer(ENCODER_NAME, device="cpu")

# ---------------------------------------------------------------------------

# Load the CVP dataset with human ratings
CVP_data = pd.read_csv("Data/annotation_data/CVP_annotations/cvp_bradley_terry_ranking_pooled_choix.csv")

# Set up 5-fold cross-validation (each fold holds out 1/5 of the questions)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Divide questions into 10 groups based on human rankings, so every validation fold
# covers the whole spectrum of tennis-relatedness.
groups = pd.qcut(CVP_data["rank"], q=10, labels=False)

# Seed sizes to test
SEED_SIZES = range(10, 51, 5)

# Create an empty list for storing correlations across folds
fold_correlations = []
start = time.time()

# Loop through the five folds
for fold, (train_idx, val_idx) in enumerate(cv.split(CVP_data, groups), start=1):

    # Training questions (4/5 of the data), sorted by human ranking
    train_CVP = CVP_data.iloc[train_idx].sort_values("rank")
    questions = train_CVP["question"].tolist()

    # Validation questions (1/5 of the data) and their human ratings
    results = CVP_data.iloc[val_idx].copy()
    test_set_CVP = results["question"].tolist()

    print(f"Fold {fold}: {len(questions)} training / {len(test_set_CVP)} validation questions", flush=True)

    for n in SEED_SIZES:

        # Top n = most on-court, bottom n = most off-court (assumes rank 1 = most tennis-related)
        on_court = questions[:n]
        off_court = questions[-n:]

        # Use these as seeds for CVP, reusing the already-loaded encoder
        cvp = ConceptVectorProjection(seeds=(on_court, off_court), encoder=encoder)

        # Score the validation questions and save them in a new column
        cvp_scores = cvp.transform(test_set_CVP)
        results[f"cvp_{n}"] = cvp_scores.flatten()

        print(f"  n={n:>2} done ({time.time() - start:.1f}s elapsed)", flush=True)

    # Spearman correlation between each seed size's scores and the human scores
    correlations = results.corr(method="spearman", numeric_only=True)["bt_score"]

    # Store only the CVP correlations for the current fold
    fold_correlations.append(correlations.filter(like="cvp_"))

# Convert correlations across folds into a dataframe
fold_correlations = pd.DataFrame(fold_correlations)

# Aggregate over the folds to get mean, std, min and max
agg_fold_correlations = fold_correlations.agg(["mean", "std", "min", "max"])

# Save as CSV
agg_fold_correlations.to_csv("cvp_seed_correlations50.csv", index_label="statistic")

# Print results
print(agg_fold_correlations)
print(f"Total time: {time.time() - start:.1f}s")