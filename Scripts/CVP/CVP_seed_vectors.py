# Libraries
import pandas as pd
from turftopic import ConceptVectorProjection
from sklearn.model_selection import StratifiedKFold

# Load the CVP dataset with human ratings
CVP_data = pd.read_csv("Data/annotation_data/CVP_annotations/cvp_bradley_terry_ranking_pooled_choix.csv")

# Set up 5-fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Divide questions into 10 groups based on human rankings. We do this to make sure we get at least 3 questions from each group, so that we cover the entire spectrum of tennis-relatedness.
groups = pd.qcut(CVP_data["rank"], q=10, labels=False)

# Create an empty list for storing correlations across folds
fold_correlations = []

# Loop through the five folds
for train_idx, val_idx in cv.split(CVP_data, groups):

    # Extract the 120 training questions and sort by human ranking
    train_CVP = CVP_data.iloc[train_idx].sort_values("rank")

    # Convert training questions to a list
    questions = train_CVP["question"].tolist()

    # Extract the 30 validation questions and their human ratings
    results = CVP_data.iloc[val_idx].copy()
    test_set_CVP = results["question"].tolist()

    # Test seed vectors ranging from n = 10 to n = 30
    for n in range(10, 31, 5):

        on_court = questions[:n]

        off_court = questions[-n:]

        # Use these as seeds for CVP
        cvp = ConceptVectorProjection(seeds=(on_court, off_court))

        # Get scores for the 30 validation questions
        cvp_scores = cvp.transform(test_set_CVP)

        # Save scores in a new column for each iteration
        results[f"cvp_{n}"] = cvp_scores.flatten()

    # Check correlation for each of the seed amounts
    correlations = results.corr(method="spearman", numeric_only=True)["bt_score"]

    # Store only the CVP correlations for the current fold
    fold_correlations.append(correlations.filter(like="cvp_"))

# Convert correlations across folds into a dataframe
fold_correlations = pd.DataFrame(fold_correlations)

# Aggregate over the folds to get mean, std, min and max
agg_fold_correlations = fold_correlations.agg(["mean", "std", "min", "max"])

# Save as CSV
agg_fold_correlations.to_csv("cvp_seed_correlations.csv", index_label="statistic")

# Print results
print(agg_fold_correlations)

