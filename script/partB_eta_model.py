
import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error
from src.features import build_features

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder,StandardScaler,FunctionTransformer)
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.base import clone
from xgboost import XGBRegressor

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


# ==========================================
# TASK 3: LINEAR AND DISTANCE-BASED MODELS
# ==========================================

# 1. Five-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 2. Linear Regression pipeline
linear_pipeline = Pipeline(steps=[
    ("features", feature_builder),
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

# 3. Evaluate Linear Regression
linear_scores = cross_val_score(
    linear_pipeline,
    x_train_raw,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error"
)

linear_rmse = -linear_scores

print("\nLinear Regression CV RMSE:")
print("Fold scores:", linear_rmse)
print("Mean CV RMSE:", linear_rmse.mean())


# 4. Evaluate KNN for odd k values from 3 to 31
knn_results = []

for k in range(3, 32, 2):

    knn_pipeline = Pipeline(steps=[
        ("features", feature_builder),
        ("preprocessor", preprocessor),
        ("model", KNeighborsRegressor(n_neighbors=k))
    ])

    scores = cross_val_score(
        knn_pipeline,
        x_train_raw,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    rmse_scores = -scores

    knn_results.append({
        "k": k,
        "mean_cv_rmse": rmse_scores.mean(),
        "std_cv_rmse": rmse_scores.std()
    })


# 5. Create comparison table
knn_results_df = pd.DataFrame(knn_results)

print("\nKNN Cross-Validation Results:")
print(knn_results_df.to_string(index=False))


# 6. Identify best KNN value
best_knn_row = knn_results_df.loc[
    knn_results_df["mean_cv_rmse"].idxmin()
]

print("\nBest KNN k:", int(best_knn_row["k"]))
print("Best KNN Mean CV RMSE:", best_knn_row["mean_cv_rmse"])


# 7. Compare Linear Regression and best KNN
comparison_df = pd.DataFrame([
    {
        "model": "Linear Regression",
        "mean_cv_rmse": linear_rmse.mean()
    },
    {
        "model": f"KNN (k={int(best_knn_row['k'])})",
        "mean_cv_rmse": best_knn_row["mean_cv_rmse"]
    }
])

print("\nFinal Model Comparison:")
print(comparison_df.to_string(index=False))


# 8. Fit Linear Regression on full training data
linear_pipeline.fit(x_train_raw, y_train)

# 9. Extract feature names and coefficients
feature_names = (
    linear_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    linear_pipeline
    .named_steps["model"]
    .coef_
)

coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_df["abs_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

# 10. Three largest coefficients by absolute magnitude
top_three = coefficient_df.nlargest(
    3, "abs_coefficient"
)

print("\nThree Largest Linear Regression Coefficients:")
print(
    top_three[
        ["feature", "coefficient"]
    ].to_string(index=False)
)


# 11. Interpret one-hot weather dummy
weather_encoder = (
    linear_pipeline
    .named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["onehot"]
)

weather_categories = weather_encoder.categories_[
    categorical_features.index("weather")
]

weather_baseline = weather_categories[0]

weather_dummy = coefficient_df[
    coefficient_df["feature"].str.endswith("weather_rain")
]

print("\nWeather baseline category:", weather_baseline)

if not weather_dummy.empty:
    print("Weather rain dummy coefficient:")
    print(weather_dummy[["feature", "coefficient"]].to_string(index=False))
else:
    print("Weather rain dummy was not found.")



# ==========================================
# TASK 4: REGULARISATION
# ==========================================

# 1. Define logarithmic alpha grid
alpha_grid = np.logspace(-3, 2, 10)

print("\nAlpha values tested:")
print(alpha_grid)


# 2. Define regularisation models
regularisation_models = {
    "Ridge": Ridge(),

    "Lasso": Lasso(
        max_iter=20000
    ),

    "ElasticNet": ElasticNet(
        max_iter=20000
    )
}


# 3. Store results
regularisation_results = {}
regularisation_summary = []


# 4. Perform cross-validation for each model
for model_name, model in regularisation_models.items():

    model_pipeline = Pipeline(steps=[
        ("features", feature_builder),
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    grid_search = GridSearchCV(
        estimator=model_pipeline,
        param_grid={
            "model__alpha": alpha_grid
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=True,
        n_jobs=1
    )

    grid_search.fit(x_train_raw, y_train)

    best_rmse = -grid_search.best_score_

    regularisation_results[model_name] = grid_search.best_estimator_

    regularisation_summary.append({
        "model": model_name,
        "best_alpha": grid_search.best_params_["model__alpha"],
        "mean_cv_rmse": best_rmse
    })

    print(f"\n{model_name} Results:")
    print("Best alpha:", grid_search.best_params_["model__alpha"])
    print("Best CV RMSE:", best_rmse)


# 5. Compare all regularisation models
regularisation_df = pd.DataFrame(
    regularisation_summary
)

print("\nRegularisation Model Comparison:")
print(regularisation_df.to_string(index=False))


# 6. Extract Lasso coefficients
best_lasso = regularisation_results["Lasso"]

lasso_coefficients = (
    best_lasso
    .named_steps["model"]
    .coef_
)

lasso_feature_names = (
    best_lasso
    .named_steps["preprocessor"]
    .get_feature_names_out()
)


# 7. Find coefficients exactly equal to zero
zero_mask = (lasso_coefficients == 0)

zero_features = lasso_feature_names[zero_mask]

zero_count = int(zero_mask.sum())

print("\nLasso Zero Coefficient Analysis:")
print("Total coefficients:", len(lasso_coefficients))
print("Exactly zero coefficients:", zero_count)

print("\nFeatures with zero coefficients:")

for feature in zero_features:
    print(feature)


# 8. Compare Ridge and ElasticNet coefficient counts
for model_name in ["Ridge", "ElasticNet"]:

    fitted_model = regularisation_results[model_name]

    coefficients = fitted_model.named_steps["model"].coef_

    print(
        f"\n{model_name} exactly zero coefficients:",
        int((coefficients == 0).sum())
    )




# ============================================================
# TASK 5: TREE ENSEMBLES
# ============================================================

# ------------------------------------------------------------
# 1. Create one common ETA validation split
# ------------------------------------------------------------

eta_train, eta_val = train_test_split(
    train,
    test_size=0.2,
    random_state=42
)

X_eta_train = eta_train.drop(columns=["delivery_time_min"])
y_eta_train = eta_train["delivery_time_min"]

X_eta_val = eta_val.drop(columns=["delivery_time_min"])
y_eta_val = eta_val["delivery_time_min"]

# Original test set is kept separate for final reporting
X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]

print("\n========== ETA VALIDATION SPLIT ==========")
print("ETA training rows:", len(eta_train))
print("ETA validation rows:", len(eta_val))


# ------------------------------------------------------------
# 2. Random Forest Regressor with OOB scoring
# ------------------------------------------------------------

rf_pipeline = Pipeline(steps=[
    ("features", clone(feature_builder)),
    ("preprocessor", clone(preprocessor)),
    ("model", RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    ))
])

# Train Random Forest on 80% ETA training split
rf_pipeline.fit(X_eta_train, y_eta_train)

rf_model = rf_pipeline.named_steps["model"]

# OOB R-squared
rf_oob_r2 = rf_model.oob_score_

# Validation R-squared
rf_val_predictions = rf_pipeline.predict(X_eta_val)

rf_val_r2 = r2_score(
    y_eta_val,
    rf_val_predictions
)

# Test R-squared (reporting figure only)
rf_test_predictions = rf_pipeline.predict(X_test)

rf_test_r2 = r2_score(
    y_test,
    rf_test_predictions
)

print("\n========== RANDOM FOREST RESULTS ==========")
print("OOB R2:", rf_oob_r2)
print("Validation R2:", rf_val_r2)
print("Test R2:", rf_test_r2)


# ------------------------------------------------------------
# 3. Random Forest: Impurity-based feature importance
# ------------------------------------------------------------

rf_feature_names = rf_pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

impurity_importance = pd.Series(
    rf_model.feature_importances_,
    index=rf_feature_names
).sort_values(ascending=False)

print("\n========== TOP 5 IMPURITY-BASED FEATURES ==========")
print(impurity_importance.head(5))


# ------------------------------------------------------------
# 4. Random Forest: Permutation feature importance
# ------------------------------------------------------------

# Transform validation data using the fitted feature builder
# and preprocessor
X_val_features = rf_pipeline.named_steps[
    "features"
].transform(X_eta_val)

X_val_transformed = rf_pipeline.named_steps[
    "preprocessor"
].transform(X_val_features)

permutation_result = permutation_importance(
    rf_model,
    X_val_transformed,
    y_eta_val,
    n_repeats=10,
    random_state=42,
    scoring="r2",
    n_jobs=-1
)

permutation_importance_scores = pd.Series(
    permutation_result.importances_mean,
    index=rf_feature_names
).sort_values(ascending=False)

print("\n========== TOP 5 PERMUTATION FEATURES ==========")
print(permutation_importance_scores.head(5))


# ------------------------------------------------------------
# 5. XGBoost with Early Stopping
# ------------------------------------------------------------

# Clone the existing feature-engineering and preprocessing
# pipeline. It will be fitted only on ETA training data.
xgb_preprocessor = clone(eta_pipeline)

X_xgb_train = xgb_preprocessor.fit_transform(
    X_eta_train,
    y_eta_train
)

X_xgb_val = xgb_preprocessor.transform(X_eta_val)

X_xgb_test = xgb_preprocessor.transform(X_test)

xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=1
)

# Early stopping uses the same ETA validation split
xgb_model.fit(
    X_xgb_train,
    y_eta_train,
    eval_set=[(X_xgb_val, y_eta_val)],
    verbose=False
)

# Best iteration selected by early stopping
print("\n========== XGBOOST RESULTS ==========")
print("Best iteration:", xgb_model.best_iteration)

# Validation R-squared
xgb_val_predictions = xgb_model.predict(X_xgb_val)

xgb_val_r2 = r2_score(
    y_eta_val,
    xgb_val_predictions
)

print("Validation R2:", xgb_val_r2)

# Test R-squared (reporting figure only)
xgb_test_predictions = xgb_model.predict(X_xgb_test)

xgb_test_r2 = r2_score(
    y_test,
    xgb_test_predictions
)

print("Test R2:", xgb_test_r2)


# ------------------------------------------------------------
# 6. Summary of Tree Ensemble Results
# ------------------------------------------------------------

tree_results = pd.DataFrame({
    "Model": ["Random Forest", "XGBoost"],
    "Validation R2": [rf_val_r2, xgb_val_r2],
    "Test R2": [rf_test_r2, xgb_test_r2]
})

print("\n========== TREE ENSEMBLE COMPARISON ==========")
print(tree_results.to_string(index=False))
