# Load librairies
import pandas as pd
from turftopic import ConceptVectorProjection

# Load CVP and GL data
CVP_data = pd.read_csv("Data/annotation_data/CVP_annotations/cvp_bradley_terry_ranking_pooled_choix.csv")

original_data = pd.read_csv("Data/tiebreaker_data/questions_dataset/questions_corpus.csv")

# Turn GL_data into list
original_data_q = original_data["question"].tolist()

# Storing results
results = original_data.copy()

# Select seed phrases for on-court and off-court (n = 30, for each group). The amount of seed vectors was determined in the script seed_vectors.py
on_court_q = CVP_data["question"][0:30].tolist()
off_court_q = CVP_data["question"][120:150].tolist()

print(on_court_q)
print(off_court_q)

# Use these as seeds for CVP
cvp = ConceptVectorProjection(seeds=(on_court_q, off_court_q))

# Get scores for the 6000+ questions
cvp_scores = cvp.transform(original_data_q)

# Add CVP scores to results
results["cvp"] = cvp_scores.flatten()

# Save results
results.to_csv("CVP_scores_original_data.csv", index=False)

print(results.head())