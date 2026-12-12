import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# 1. Load customer data
customers = pd.read_csv("data/customers.csv")

print("Dataset shape:", customers.shape)


# 2. Select the four behavioural features
feature_columns = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[feature_columns].copy()


# 3. Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nStandardized feature shape:", X_scaled.shape)


# 4. Define Dunn Index calculation
def calculate_dunn_index(X, labels):

    unique_clusters = np.unique(labels)

    # Maximum diameter within any cluster
    max_diameter = 0.0

    for cluster in unique_clusters:
        cluster_points = X[labels == cluster]

        if len(cluster_points) > 1:
            distances = cdist(
                cluster_points,
                cluster_points,
                metric="euclidean"
            )

            diameter = np.max(distances)
            max_diameter = max(max_diameter, diameter)

    # Minimum distance between two different clusters
    min_intercluster_distance = float("inf")

    for i in range(len(unique_clusters)):
        for j in range(i + 1, len(unique_clusters)):

            cluster_a = X[labels == unique_clusters[i]]
            cluster_b = X[labels == unique_clusters[j]]

            distances = cdist(
                cluster_a,
                cluster_b,
                metric="euclidean"
            )

            min_distance = np.min(distances)

            min_intercluster_distance = min(
                min_intercluster_distance,
                min_distance
            )

    if max_diameter == 0:
        return np.nan

    return min_intercluster_distance / max_diameter


# 5. Run K-Means for K = 2 to 7
results = []

for k in range(2, 8):

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    wcss = kmeans.inertia_

    dunn_index = calculate_dunn_index(
        X_scaled,
        labels
    )

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn_index
    })

    print(
        f"K={k} | "
        f"WCSS={wcss:.4f} | "
        f"Dunn Index={dunn_index:.6f}"
    )


# 6. Display comparison table
results_df = pd.DataFrame(results)

print("\nCUSTOMER SEGMENTATION RESULTS")
print(results_df.to_string(index=False))


# 7. Save results
results_df.to_csv(
    "reports/partC_kmeans_comparison.csv",
    index=False
)

print("\nTask 1 computation completed.")

chosen_k = 3

final_kmeans = KMeans(
    n_clusters=chosen_k,
    init="k-means++",
    n_init=10,
    random_state=42
)

customers["segment_id"] = final_kmeans.fit_predict(X_scaled)

# Save customer segment assignments
customers.to_csv(
    "reports/partC_customer_segments.csv",
    index=False
)

print("\nSelected K:", chosen_k)
print("\nCustomer count per segment:")
print(customers["segment_id"].value_counts().sort_index())

print("\nCustomer segment assignments saved successfully.")

segment_profiles = customers.groupby("segment_id").agg(
    customer_count=("customer_id", "count"),
    monthly_orders=("monthly_orders", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    promo_share=("promo_share", "mean"),
    late_night_share=("late_night_share", "mean")
).reset_index()

print("\nTASK 2: CUSTOMER SEGMENT PROFILES")
print(segment_profiles.round(3).to_string(index=False))

# Save segment profiles
segment_profiles.to_csv(
    "reports/partC_segment_profiles.csv",
    index=False
)

print("\nSegment profiles saved successfully.")



# 1. PCA to calculate explained variance
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_scaled)

explained_variance = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("\nPCA EXPLAINED VARIANCE")
for i, variance in enumerate(explained_variance):
    print(
        f"PC{i+1}: {variance:.4f} "
        f"({variance * 100:.2f}%)"
    )

# 2. Components required to retain 95% variance
components_95 = np.argmax(
    cumulative_variance >= 0.95
) + 1

print("\nCumulative explained variance:")
print(np.round(cumulative_variance, 4))

print(
    "\nComponents required for 95% variance:",
    components_95
)

# 3. PCA with first two components
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

# 4. Save PCA coordinates
pca_results = pd.DataFrame({
    "PC1": X_pca_2d[:, 0],
    "PC2": X_pca_2d[:, 1],
    "segment_id": customers["segment_id"]
})

pca_results.to_csv(
    "reports/partC_pca_coordinates.csv",
    index=False
)

# 5. Scatter plot
plt.figure(figsize=(9, 6))

for segment in sorted(customers["segment_id"].unique()):
    mask = customers["segment_id"] == segment

    plt.scatter(
        X_pca_2d[mask, 0],
        X_pca_2d[mask, 1],
        label=f"Segment {segment}",
        alpha=0.6
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Customer Segments - PCA Visualization")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/partC_pca_scatter.png",
    dpi=150
)

plt.show()

print("\nPCA coordinates and scatter plot saved.")


from src.cleaning import clean_orders
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

# 1. Load and clean orders
orders_raw = pd.read_csv("data/orders.csv")
orders_clean = clean_orders(orders_raw)

print("\nCleaned orders shape:", orders_clean.shape)

# 2. Load ground-truth anomaly IDs
truth = pd.read_csv("data/anomaly_truth.csv")
truth_ids = set(truth["order_id"].astype(str))

# Match ground truth with cleaned orders
y_true = orders_clean["order_id"].astype(str).isin(truth_ids).astype(int)

print("Known anomalies present after cleaning:", y_true.sum())
print("Total cleaned orders:", len(orders_clean))

# 3. Z-SCORE METHOD
mean_value = orders_clean["order_value_inr"].mean()
std_value = orders_clean["order_value_inr"].std()

z_scores = (
    (orders_clean["order_value_inr"] - mean_value) / std_value
)

orders_clean["zscore_anomaly"] = (z_scores.abs() > 3).astype(int)

# 4. IQR METHOD
q1 = orders_clean["order_value_inr"].quantile(0.25)
q3 = orders_clean["order_value_inr"].quantile(0.75)

iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

orders_clean["iqr_anomaly"] = (
    (orders_clean["order_value_inr"] < lower_fence) |
    (orders_clean["order_value_inr"] > upper_fence)
).astype(int)

# 5. ISOLATION FOREST
anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

X_anomaly = orders_clean[anomaly_features].copy()

imputer = SimpleImputer(strategy="median")
X_anomaly_imputed = imputer.fit_transform(X_anomaly)

isolation_model = IsolationForest(
    contamination=0.01,
    random_state=42
)

isolation_predictions = isolation_model.fit_predict(X_anomaly_imputed)

# Isolation Forest returns -1 for anomalies and 1 for normal rows
orders_clean["isolation_anomaly"] = (
    isolation_predictions == -1
).astype(int)

# 6. EVALUATE ALL THREE METHODS
methods = {
    "Z-Score": orders_clean["zscore_anomaly"],
    "IQR": orders_clean["iqr_anomaly"],
    "Isolation Forest": orders_clean["isolation_anomaly"]
}

evaluation_results = []

for method_name, predictions in methods.items():
    evaluation_results.append({
        "Method": method_name,
        "Anomalies Detected": int(predictions.sum()),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1 Score": f1_score(y_true, predictions, zero_division=0)
    })

evaluation_df = pd.DataFrame(evaluation_results)

print("\nTASK 3: ANOMALY DETECTION RESULTS")
print(evaluation_df.to_string(index=False))

# 7. SAVE RESULTS
evaluation_df.to_csv(
    "reports/partC_anomaly_evaluation.csv",
    index=False
)

orders_clean[[
    "order_id",
    "zscore_anomaly",
    "iqr_anomaly",
    "isolation_anomaly"
]].to_csv(
    "reports/partC_anomaly_predictions.csv",
    index=False
)

print("\nAnomaly evaluation and predictions saved successfully.")


contamination_values = [0.005, 0.01, 0.02]

sensitivity_results = []

for contamination in contamination_values:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = (model.fit_predict(X_anomaly_imputed) == -1).astype(int)

    sensitivity_results.append({
        "Contamination": contamination,
        "Anomalies Detected": int(predictions.sum()),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1 Score": f1_score(y_true, predictions, zero_division=0)
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nTASK 4: ISOLATION FOREST SENSITIVITY")
print(sensitivity_df.to_string(index=False))

sensitivity_df.to_csv(
    "reports/partC_anomaly_sensitivity.csv",
    index=False
)

print("\nSensitivity results saved successfully.")


from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load interactions
interactions = pd.read_csv("data/interactions.csv")

# 2. Split ratings into training and testing sets
train_interactions, test_interactions = train_test_split(
    interactions,
    test_size=0.2,
    random_state=42
)

print("\nTraining ratings:", len(train_interactions))
print("Testing ratings:", len(test_interactions))

# 3. Create user-restaurant rating matrix using training data
rating_matrix = train_interactions.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

# Calculate user means using training ratings only
user_means = rating_matrix.mean(axis=1)
global_mean = train_interactions["rating"].mean()

# 4. User mean-centering
centered_matrix = rating_matrix.sub(user_means, axis=0)

# Missing ratings become zero after centering
centered_matrix = centered_matrix.fillna(0)

# 5. Calculate item-item cosine similarity
item_similarity = cosine_similarity(centered_matrix.T)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=rating_matrix.columns,
    columns=rating_matrix.columns
)

print("\nRating matrix shape:", rating_matrix.shape)

total_possible = rating_matrix.shape[0] * rating_matrix.shape[1]
observed_ratings = int(rating_matrix.notna().sum().sum())
matrix_sparsity = 1 - (observed_ratings / total_possible)

print("Observed training ratings:", observed_ratings)
print("Matrix sparsity:", round(matrix_sparsity * 100, 2), "%")

# 6. Prediction function
def predict_item_based(user_id, restaurant_id):

    # Fallback for unseen users or restaurants
    if user_id not in rating_matrix.index:
        return global_mean

    if restaurant_id not in item_similarity_df.columns:
        return user_means.loc[user_id]

    user_ratings = rating_matrix.loc[user_id].dropna()

    # Exclude target restaurant if already rated
    user_ratings = user_ratings.drop(
        labels=[restaurant_id],
        errors="ignore"
    )

    if len(user_ratings) == 0:
        return user_means.loc[user_id]

    similarities = item_similarity_df.loc[
        restaurant_id, user_ratings.index
    ]

    centered_ratings = (
        user_ratings - user_means.loc[user_id]
    )

    denominator = similarities.abs().sum()

    if denominator == 0:
        return user_means.loc[user_id]

    prediction = (
        user_means.loc[user_id]
        + (similarities * centered_ratings).sum() / denominator
    )

    # Keep predictions within the observed rating scale
    return float(np.clip(
        prediction,
        interactions["rating"].min(),
        interactions["rating"].max()
    ))

# 7. Compare global mean baseline with item-based model
y_actual = test_interactions["rating"].to_numpy()

baseline_predictions = np.full(
    len(test_interactions),
    global_mean
)

item_predictions = np.array([
    predict_item_based(row.user_id, row.restaurant_id)
    for row in test_interactions.itertuples(index=False)
])

baseline_rmse = np.sqrt(
    mean_squared_error(y_actual, baseline_predictions)
)

item_rmse = np.sqrt(
    mean_squared_error(y_actual, item_predictions)
)

print("\nTASK 5: RMSE COMPARISON")
print("Global Mean Baseline RMSE:", round(baseline_rmse, 4))
print("Item-Based CF RMSE:", round(item_rmse, 4))

# 8. Recommend top 5 unseen restaurants for users 1, 2 and 3
all_restaurants = sorted(interactions["restaurant_id"].unique())

recommendation_results = []

for user_id in [1, 2, 3]:

    if user_id in rating_matrix.index:
        already_rated = set(
            rating_matrix.loc[user_id].dropna().index
        )
    else:
        already_rated = set(
            interactions.loc[
                interactions["user_id"] == user_id,
                "restaurant_id"
            ]
        )

    candidates = [
        restaurant_id
        for restaurant_id in all_restaurants
        if restaurant_id not in already_rated
    ]

    recommendations = [
        (
            restaurant_id,
            predict_item_based(user_id, restaurant_id)
        )
        for restaurant_id in candidates
    ]

    top_5 = sorted(
        recommendations,
        key=lambda x: x[1],
        reverse=True
    )[:5]

    print(f"\nTop 5 recommendations for User {user_id}:")

    for rank, (restaurant_id, predicted_rating) in enumerate(top_5, 1):
        print(
            f"{rank}. Restaurant ID: {restaurant_id} | "
            f"Predicted Rating: {predicted_rating:.3f}"
        )

        recommendation_results.append({
            "user_id": user_id,
            "rank": rank,
            "restaurant_id": restaurant_id,
            "predicted_rating": predicted_rating
        })

# 9. Save recommendations and evaluation
recommendation_df = pd.DataFrame(recommendation_results)

recommendation_df.to_csv(
    "reports/partC_top5_recommendations.csv",
    index=False
)

pd.DataFrame([{
    "Global Mean RMSE": baseline_rmse,
    "Item-Based CF RMSE": item_rmse,
    "Matrix Sparsity": matrix_sparsity,
    "Training Ratings": len(train_interactions),
    "Testing Ratings": len(test_interactions)
}]).to_csv(
    "reports/partC_recommendation_evaluation.csv",
    index=False
)

print("\nTask 5 recommendation results saved successfully.")



# DEBUG: CHECK USER 1 RECOMMENDATION SCORES

print("\nUSER 1 TRAINING RATINGS:")
print(rating_matrix.loc[1].dropna())

print("\nUSER 1 MEAN RATING:")
print(user_means.loc[1])

print("\nUSER 1 TOP CANDIDATE SIMILARITY:")
user1_rated = rating_matrix.loc[1].dropna().index

for restaurant_id in [1, 2, 3, 4, 5]:
    if restaurant_id in item_similarity_df.columns:
        similarities = item_similarity_df.loc[
            restaurant_id, user1_rated
        ]
        print(
            restaurant_id,
            "Similarity sum:", round(similarities.abs().sum(), 4),
            "Prediction:", round(
                predict_item_based(1, restaurant_id), 4
            )
        )
