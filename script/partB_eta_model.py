
import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error
from src.features import build_features

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder,StandardScaler,FunctionTransformer)
from sklearn.impute import SimpleImputer

train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

train_mean = train["delivery_time_min"].mean()
baseline_pred = np.full(len(test), train_mean)

baseline_rmse = np.sqrt(
    mean_squared_error(
        test["delivery_time_min"],
        baseline_pred
    )
)

target_rmse = baseline_rmse * 0.70

print("Training mean:", train_mean)
print("Baseline RMSE:", baseline_rmse)
print("Required final RMSE:", target_rmse)

freq_counts = train["restaurant_id"].value_counts().to_dict()

train_features = build_features(train, freq_counts)
test_features = build_features(test, freq_counts)

# 4. Select numerical and categorical features

numeric_features = [
    "order_value_inr",
    "distance_km",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_rain_interaction",
    "rating",
    "avg_prep_min"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
    "price_tier",
    "promo_used"
]


numeric_transform = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transform = Pipeline(steps=(
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(drop="first",handle_unknown="ignore"))
))

preprocessor =  ColumnTransformer(
    transformers=[
        ("num",numeric_transform,numeric_features),
        ("cat",categorical_transform,categorical_features)
    ]
)

feature_builder = FunctionTransformer(
    build_features,
    kw_args={"freq_counts":freq_counts},
    validate=False
)

eta_pipeline = Pipeline(steps=[
    ("features",feature_builder),
    ("preprocessor",preprocessor)
])
print("\nTrain feature columns:")
print(train_features.columns.to_list())

print("\nTest feature columns:")
print(test_features.columns.to_list())

print("\nSample restaurant features:")
print(
    train_features[
        ["restaurant_id", "cuisine", "rating",
         "avg_prep_min", "price_tier", "restaurant_freq"]
    ].head()
)

print("\nMissing restaurant frequency values:")
print(test_features["restaurant_freq"].isna().sum())


print(
    train_features[
        ["distance_km", "weather", "is_rain",
         "distance_rain_interaction"]
    ].head(10)
)

print("\nDistance band check:")
print(
    train_features[
        ["distance_km", "distance_band"]
    ].head(10)
)

excluded_columns = [
    "order_id",
    "customer_id",
    "items",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier"
]

x_train_raw = train.drop(columns=excluded_columns)
x_test_raw = test.drop(columns=excluded_columns)

y_train =  train["delivery_time_min"]
y_test =  test["delivery_time_min"]

x_train_processed = eta_pipeline.fit_transform(x_train_raw)

x_test_processed = eta_pipeline.fit_transform(x_test_raw)


print("\nProcessed training shape:", x_train_processed.shape)
print("Processed testing shape:", x_test_processed.shape)

# 12. Check full column rank

if hasattr(x_train_processed, "toarray"):
    X_train_dense = x_train_processed.toarray()
else:
    X_train_dense = x_train_processed

design_matrix = np.column_stack([
    np.ones(len(X_train_dense)),
    X_train_dense
])

rank = np.linalg.matrix_rank(design_matrix)

print("\nDesign matrix shape:", design_matrix.shape)
print("Design matrix rank:", rank)
print("Expected full rank:", X_train_dense.shape[1] + 1)