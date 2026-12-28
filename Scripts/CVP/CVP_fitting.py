# Load librairies
import pandas as pd
from turftopic import ConceptVectorProjection


# Load CVP and GL data
CVP_data = pd.read_csv("Data/annotation_data/CVP_annotations/cvp_bradley_terry_ranking_pooled_choix.csv")

GL_data = pd.read_csv("Data/annotation_data/gold_label_annotations/gl_bradley_terry_ranking_pooled_choix.csv")

# Turn GL_data into list
GL_data_q = GL_data["question"].tolist()


# Select seed phrases for on-court and off-court (n = 30, for each group). The amount of seed vectors was determined in the script CVP_seed_vectors.py
on_court_q = CVP_data["question"][0:30].tolist()
off_court_q = CVP_data["question"][120:150].tolist()

# Use these as seeds for CVP
cvp = ConceptVectorProjection(seeds=(on_court_q, off_court_q))

# Get scores for the 150 GL questions
cvp_scores = cvp.transform(GL_data_q)

# resulst
results = pd.DataFrame({
    "question": GL_data_q,
    "CVP_score": cvp_scores.flatten()
})

# Save results
results.to_csv("CVP_scores.csv", index=False)

# Print results
print(results.head())
print(results.tail())