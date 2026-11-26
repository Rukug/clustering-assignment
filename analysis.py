from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "gym_members.csv")

print("Rows and columns:", data.shape)

print("\nFirst five members:")
print(data.head())

print("\nMissing values:")
print(data.isna().sum())

print(
    "\nAverage monthly extras spend:",
    round(data["monthly_extras_spend"].mean(), 2),
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Leave out member_id: it identifies members, not their characteristics.
features = [
    "age",
    "visits_per_month",
    "avg_visit_minutes",
    "classes_per_month",
    "months_member",
    "monthly_extras_spend",
]

X = data[features]

X_train, X_test = train_test_split(
    X,
    test_size=0.30,
    random_state=42,
)

# Learn the scaling from training members only.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaling to test members.
X_test_scaled = scaler.transform(X_test)

print("\nTraining members:", len(X_train))
print("Test members:", len(X_test))
print("Features used:", features)
print("Scaling complete.")
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

models = {}
train_spread = []
test_spread = []

for k in range(1, 9):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20,
    )

    model.fit(X_train_scaled)
    models[k] = model

    train_spread.append(model.inertia_)

    # Assign test members to the trained centers. Do not refit.
    test_spread.append(-model.score(X_test_scaled))

results = pd.DataFrame({
    "k": range(1, 9),
    "Training spread": train_spread,
    "Test spread": test_spread,
})

print("\nSpread by number of clusters:")
print(results.round(2).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for ax, values, title in zip(
    axes,
    [train_spread, test_spread],
    ["Training members", "Test members"],
):
    ax.plot(range(1, 9), values, marker="o", color="#23367B")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Sum of squared distances")
    ax.set_xticks(range(1, 9))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(folder / "elbow_plot.png", dpi=300)
plt.close(fig)

print("\nSaved elbow_plot.png") 
chosen_k = 4
final_model = models[chosen_k]

# Convert centers back to the original units.
centers = pd.DataFrame(
    scaler.inverse_transform(final_model.cluster_centers_),
    columns=features,
)

centers.index.name = "Cluster"

print("\nTraining cluster centers:")
print(centers.round(2).to_string())

# Assign all 330 members using the existing scaler and model.
all_scaled = scaler.transform(X)
data["cluster"] = final_model.predict(all_scaled)

print("\nMember counts across all 330 members:")
print(data["cluster"].value_counts().sort_index().to_string()) 
import numpy as np

segment_names = {
    0: "New occasional visitors",
    1: "Long-term regulars",
    2: "Frequent solo visitors",
    3: "Class enthusiasts",
}

# Net value if a member receives the credit:
# Below $20 extras spend: $25 × 60% margin - $10 credit = +$5
# At least $20 extras spend: no extra spending, so -$10
data["net_if_credit"] = np.where(
    data["monthly_extras_spend"] < 20,
    5,
    -10,
)

# Choose the credit policy using training members only.
training_value = (
    data.loc[X_train.index]
    .groupby("cluster")["net_if_credit"]
    .mean()
)

credit_clusters = training_value[
    training_value > 0
].index.tolist()

print("\nTraining net per member if given credit:")
print(training_value.round(2).to_string())

print("\nSegments selected for the credit:")
for cluster in credit_clusters:
    print(f"{cluster}: {segment_names[cluster]}")

# Apply the selected policy to all 330 members.
data["gets_credit"] = data["cluster"].isin(credit_clusters)

baseline_net = data["net_if_credit"].sum()
v1_net = data.loc[data["gets_credit"], "net_if_credit"].sum()

print(f"\nBaseline monthly net: ${baseline_net:,.2f}")
print(f"V1 monthly net: ${v1_net:,.2f}")
print(f"Monthly improvement: ${v1_net - baseline_net:,.2f}")
def member_decision(member):
    row = pd.DataFrame([member], columns=features)
    scaled_row = scaler.transform(row)

    cluster = int(final_model.predict(scaled_row)[0])
    segment = segment_names[cluster]
    gets_credit = cluster in credit_clusters

    return cluster, segment, gets_credit


new_member = {
    "age": 30,
    "visits_per_month": 4,
    "avg_visit_minutes": 42,
    "classes_per_month": 1,
    "months_member": 5,
    "monthly_extras_spend": 10,
}

cluster, segment, gets_credit = member_decision(new_member)

print("\nNew member:")
print("Cluster:", cluster)
print("Segment:", segment)
print("Give $10 credit:", "Yes" if gets_credit else "No")
results.to_csv(folder / "elbow_results.csv", index=False)
centers.to_csv(folder / "training_cluster_centers.csv")

data.to_csv(folder / "member_segments.csv", index=False)

summary = [
    "Gym member clustering",
    f"Members: {len(data)}",
    f"Training members: {len(X_train)}",
    f"Test members: {len(X_test)}",
    f"Chosen k: {chosen_k}",
    f"Baseline test spread: {test_spread[0]:.2f}",
    f"V1 test spread: {test_spread[chosen_k - 1]:.2f}",
    f"Credit clusters: {credit_clusters}",
    f"Baseline monthly net: ${baseline_net:,.2f}",
    f"V1 monthly net: ${v1_net:,.2f}",
    f"Monthly improvement: ${v1_net - baseline_net:,.2f}",
    f"New member segment: {segment}",
    f"New member receives credit: {gets_credit}",
]

(folder / "analysis_results.txt").write_text(
    "\n".join(summary),
    encoding="utf-8",
)

print("\nSaved results and member assignments.")