import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import pandas as pd

# first we load the human ratings (GL dataset) and model scores from perplexity and CVP
GL_data = pd.read_csv("Data/annotation_data/gold_label_annotations/gl_bradley_terry_ranking_pooled_choix.csv")
perplex_data = pd.read_csv("Data/perplexity/gold_labels_150_perplexity_scores.csv")
CVP_data = pd.read_csv("Data/CVP_data/CVP_scores.csv")

# then we match each question across all three datasets
combined = GL_data.merge(perplex_data, on="question", validate="one_to_one")
combined = combined.merge(CVP_data, on="question", validate="one_to_one")

scores = combined[["bt_score", "perplexity", "CVP_score"]].copy()

# we reverse perplexity so higher scores indicate greater tennis relevance (because in the paper, lower scores indicate tennis-relevant questions)
scores["perplexity"] = -scores["perplexity"]

scores.columns = ["Human (BT)", "Perplexity", "CVP"]

# Test each model against the human ratings
for model in ["Perplexity", "CVP"]:
    rho, p = spearmanr(scores["Human (BT)"], scores[model])
    print(f"Human ratings vs {model}: rho = {rho:.3f}")

