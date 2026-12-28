import pandas as pd

# Load responses
alex = pd.read_csv("responses_Alex_round1.csv")
anders = pd.read_csv("responses_Anders_round1.csv")

# Match identical question pairs
df = alex.merge(anders, on="pair_id", suffixes=("_alex", "_anders"),
                validate="one_to_one")

# Check that all 75 pairs are matched
assert len(df) == 75

# Calculate agreement
df["agreement"] = df["winner_id_alex"] == df["winner_id_anders"]

print(f"Agreements: {df['agreement'].sum()} / {len(df)}")
print(f"Agreement: {df['agreement'].mean() * 100:.2f}%")