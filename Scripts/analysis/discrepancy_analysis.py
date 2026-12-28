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

print(combined.head())

scores = combined[["bt_score", "perplexity", "CVP_score", "question_id", "question"]].copy()

# we reverse perplexity so higher scores indicate greater tennis relevance (because in the paper, lower scores indicate tennis-relevant questions)
scores["perplexity"] = -scores["perplexity"]

# Convert scores into percentile ranks
scores["cvp_pct"] = scores["CVP_score"].rank(pct=True) * 100
scores["perplexity_pct"] = scores["perplexity"].rank(pct=True) * 100
scores["human_pct"] = scores["bt_score"].rank(pct=True) * 100

# Calculate directional discrepancy
scores["discrepancy"] = scores["cvp_pct"] - scores["perplexity_pct"]

# # Print relevant columns
cols = [
    "question_id", "question", "cvp_pct",
    "perplexity_pct", "human_pct", "discrepancy"
]

# CVP indicates greater tennis relevance
# Extract the 10 largest discrepancies in each direction
cvp_high = scores.nlargest(5, "discrepancy")[cols].copy()
ppl_high = scores.nsmallest(5, "discrepancy")[cols].copy()

# Combine into one dataframe
top10 = pd.concat([cvp_high, ppl_high], ignore_index=True)

print(top10)

# Save to CSV
#top10.round(2).to_csv("top_discrepancies.csv", index=False)


# Making a pretty plot

# Extract the percentile scores
data = top10[["cvp_pct", "perplexity_pct", "human_pct"]]

# Create two axes sharing the same y-axis
fig, (questions, ax) = plt.subplots(
    1, 2, figsize=(10, 8.5), sharey=True,
    width_ratios=[1.35, 1], layout="constrained",
    dpi=150
)

# Create the heatmap
sns.heatmap(
    data, ax=ax,
    cmap="Blues", vmin=0, vmax=100,
    annot=True, fmt=".1f",
    linewidths=1,
    yticklabels=False,
    xticklabels=["CVP", "Reversed\nperplexity", "Human"],
    cbar_kws={"label": "Tennis relevance percentile"}
)

ax.xaxis.tick_top()
ax.tick_params(length=0)

# Add interview questions and bold question IDs
questions.axis("off")
questions.set_title("Interview questions", loc="left", fontsize=12, pad=6, weight="bold")

for i, question in enumerate(top10["question"].str.wrap(54)):
    questions.text(0, i + 0.5, f"Q{i+1:02d}", va="center", weight="bold")
    questions.text(0.1, i + 0.5, question, va="center")
    questions.axhline(i, color="lightgrey", lw=0.5)

fig.suptitle("Discrepancy Analysis", weight="bold", fontsize = 16)

plt.savefig("tennis_percentiles.png", dpi = 600)
plt.show()


# Additioanl dumbell plot for appendix

# One position per question, in the same order as the heatmap
y = top10.index + 0.5
fig, ax = plt.subplots(figsize=(10, 8.5))
fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.08)

# Connect the two model percentiles
ax.hlines(y, top10["cvp_pct"], top10["perplexity_pct"], color="#91a4b7", lw=2, zorder=0)

# Add the models and the human rankings
ax.scatter(top10["cvp_pct"], y, color="#006c82", s=85, label="CVP")
ax.scatter(top10["perplexity_pct"], y, color="#af4616", s=75, marker="D", label="Reversed perplexity")
ax.scatter(top10["human_pct"], y - 0.18, color="black", s=70, marker="v", label="Human (Bradley–Terry)")

# Label the questions and separate the two directions
ax.set_yticks(y, [f"Q{i+1:02d}" for i in top10.index], weight="bold")
ax.set(xlim=(-2, 102), ylim=(len(top10), 0), xlabel="Tennis relevance percentile")
mid = len(top10) // 2
ax.axhline(mid, color="lightgrey", lw=1)
ax.tick_params(length=0)
ax.set_axisbelow(True)
ax.grid(axis="x", color="lightgrey", lw=0.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=3, frameon=False)
sns.despine(left=True, bottom=True)

fig.suptitle("Where CVP and perplexity disagreed most", weight="bold")
plt.savefig("tennis_dumbbell.png")
plt.show()
