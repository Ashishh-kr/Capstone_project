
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
from sklearn.model_selection import RandomizedSearchCV

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.base import clone
from xgboost import XGBRegressor

import hashlib
import json
import itertools
import joblib

from pathlib import Path

from sklearn.model_selection import (
    KFold,
    ParameterGrid,
    ParameterSampler,
    cross_validate
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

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
raw_test = pd.read_csv(
    "data/test.csv",
    keep_default_na=False,
    na_values=[""]
)

raw_test = pd.read_csv(
    "data/test.csv",
    keep_default_na=False,
    na_values=[""]
)

test_distance_missing = raw_test["distance_km"].isna().reset_index(drop=True)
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


train_raw = pd.read_csv(
    "data/train.csv",
    keep_default_na=False,
    na_values=[""]
)

test_raw = pd.read_csv(
    "data/test.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Raw training data:", train_raw.shape)
print("Raw test data:", test_raw.shape)


# ------------------------------------------------------------
# 2. REUSE TASK 5 VALIDATION SPLIT
# ------------------------------------------------------------
# eta_train and eta_val were created in Task 5.
# We are reusing their indexes; no new split is created.

eta_train_raw = train_raw.loc[eta_train.index].copy()
eta_val_raw = train_raw.loc[eta_val.index].copy()

X_fit = eta_train_raw.drop(columns=["delivery_time_min"])
y_fit = eta_train_raw["delivery_time_min"]

X_val = eta_val_raw.drop(columns=["delivery_time_min"])
y_val = eta_val_raw["delivery_time_min"]

X_full = train_raw.drop(columns=["delivery_time_min"])
y_full = train_raw["delivery_time_min"]

X_test = test_raw.drop(columns=["delivery_time_min"])
y_test_final = test_raw["delivery_time_min"]

print("\nETA training rows:", len(X_fit))
print("ETA validation rows:", len(X_val))
print("Full training rows:", len(X_full))
print("Test rows:", len(X_test))


# ------------------------------------------------------------
# 3. DATA VERSION: SHA-256 HASH OF data/train.csv
# ------------------------------------------------------------

data_version = hashlib.sha256(
    Path("data/train.csv").read_bytes()
).hexdigest()

print("\nData version:", data_version)


# ------------------------------------------------------------
# 4. FEATURE ENGINEERING SETUP
# ------------------------------------------------------------
# Frequency counts are calculated using training data only.

freq_counts_task6 = (
    train_raw["restaurant_id"]
    .value_counts()
    .to_dict()
)

feature_builder_task6 = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts_task6},
    validate=False
)


# ------------------------------------------------------------
# 5. CREATE A REUSABLE ETA PIPELINE
# ------------------------------------------------------------

def make_eta_pipeline(model):

    return Pipeline(steps=[
        (
            "features",
            clone(feature_builder_task6)
        ),
        (
            "preprocessor",
            clone(preprocessor)
        ),
        (
            "model",
            model
        )
    ])


# ------------------------------------------------------------
# 6. CROSS-VALIDATION SETUP
# ------------------------------------------------------------

cv_strategy = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ------------------------------------------------------------
# 7. EXPERIMENT LOG SETUP
# ------------------------------------------------------------

experiment_rows = []

log_columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]


def record_experiment(
    run_id,
    model_name,
    params,
    cv_rmse_mean,
    cv_rmse_std,
    val_rmse,
    notes
):

    experiment_rows.append({
        "run_id": run_id,
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": notes
    })


# ------------------------------------------------------------
# 8. EXHAUSTIVE GRID SEARCH: RIDGE REGRESSION
# ------------------------------------------------------------

ridge_pipeline = make_eta_pipeline(
    Ridge()
)

ridge_param_grid = {
    "model__alpha": [
        0.01,
        0.1,
        1,
        5,
        10,
        20,
        50,
        100
    ]
}

ridge_grid_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv_strategy,
    refit=False,
    n_jobs=1,
    return_train_score=False
)

ridge_grid_search.fit(
    X_fit,
    y_fit
)

print("\nRidge Grid Search completed.")
print("Ridge configurations:", len(ridge_grid_search.cv_results_["params"]))


# Evaluate every Ridge configuration on the SAME validation split.

for i, params in enumerate(ridge_grid_search.cv_results_["params"]):

    candidate = make_eta_pipeline(
        Ridge()
    )

    candidate.set_params(**params)

    candidate.fit(
        X_fit,
        y_fit
    )

    val_predictions = candidate.predict(X_val)

    val_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            val_predictions
        )
    )

    cv_rmse_mean = -ridge_grid_search.cv_results_[
        "mean_test_score"
    ][i]

    cv_rmse_std = ridge_grid_search.cv_results_[
        "std_test_score"
    ][i]

    record_experiment(
        run_id=f"RIDGE_{i + 1:02d}",
        model_name="Ridge",
        params=params,
        cv_rmse_mean=cv_rmse_mean,
        cv_rmse_std=cv_rmse_std,
        val_rmse=val_rmse,
        notes="Exhaustive Grid Search; validation on Task 5 split."
    )

    print(
        f"Ridge {i + 1}: "
        f"CV RMSE={cv_rmse_mean:.4f}, "
        f"Validation RMSE={val_rmse:.4f}"
    )


# ------------------------------------------------------------
# 9. RANDOMIZED SEARCH: RANDOM FOREST
# ------------------------------------------------------------

rf_pipeline = make_eta_pipeline(
    RandomForestRegressor(
        random_state=42,
        n_jobs=1
    )
)

rf_param_distributions = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.7, 1.0]
}

rf_random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv_strategy,
    refit=False,
    random_state=42,
    n_jobs=1,
    return_train_score=False
)

rf_random_search.fit(
    X_fit,
    y_fit
)

print("\nRandom Forest Randomized Search completed.")
print("Random Forest configurations:", len(rf_random_search.cv_results_["params"]))


# Evaluate all 20 sampled configurations on the SAME validation split.

for i, params in enumerate(rf_random_search.cv_results_["params"]):

    candidate = make_eta_pipeline(
        RandomForestRegressor(
            random_state=42,
            n_jobs=1
        )
    )

    candidate.set_params(**params)

    candidate.fit(
        X_fit,
        y_fit
    )

    val_predictions = candidate.predict(X_val)

    val_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            val_predictions
        )
    )

    cv_rmse_mean = -rf_random_search.cv_results_[
        "mean_test_score"
    ][i]

    cv_rmse_std = rf_random_search.cv_results_[
        "std_test_score"
    ][i]

    record_experiment(
        run_id=f"RF_{i + 1:02d}",
        model_name="RandomForest",
        params=params,
        cv_rmse_mean=cv_rmse_mean,
        cv_rmse_std=cv_rmse_std,
        val_rmse=val_rmse,
        notes="20 sampled configurations; validation on Task 5 split."
    )

    print(
        f"Random Forest {i + 1}: "
        f"CV RMSE={cv_rmse_mean:.4f}, "
        f"Validation RMSE={val_rmse:.4f}"
    )


# ------------------------------------------------------------
# 10. SELECT THE BEST MODEL USING VALIDATION RMSE
# ------------------------------------------------------------
# Test metrics are NOT used for model selection.

best_experiment = min(
    experiment_rows,
    key=lambda row: row["val_rmse"]
)

best_model_name = best_experiment["model"]

best_params = json.loads(
    best_experiment["params_json"]
)

print("\nBest model:", best_model_name)
print("Best parameters:", best_params)
print("Best validation RMSE:", best_experiment["val_rmse"])


# ------------------------------------------------------------
# 11. REFIT SELECTED MODEL ON FULL TRAINING DATA
# ------------------------------------------------------------

if best_model_name == "Ridge":

    final_estimator = Ridge()

else:

    final_estimator = RandomForestRegressor(
        random_state=42,
        n_jobs=1
    )


final_pipeline = make_eta_pipeline(
    final_estimator
)

final_pipeline.set_params(**best_params)

final_pipeline.fit(
    X_full,
    y_full
)

print("\nFinal model fitted on full training data.")


# ------------------------------------------------------------
# 12. EVALUATE TEST SET ONLY ONCE
# ------------------------------------------------------------

test_predictions = final_pipeline.predict(
    X_test
)

final_test_rmse = np.sqrt(
    mean_squared_error(
        y_test_final,
        test_predictions
    )
)

final_test_mae = mean_absolute_error(
    y_test_final,
    test_predictions
)

final_test_r2 = r2_score(
    y_test_final,
    test_predictions
)

print("\nFINAL TEST RESULTS")
print("Test RMSE:", final_test_rmse)
print("Test MAE:", final_test_mae)
print("Test R2:", final_test_r2)
print("\nTEST DATA COLUMNS:")
print(X_test.columns.tolist())

print("\nTEST DATA SAMPLE:")
print(X_test.head())

# ------------------------------------------------------------
# 12A. SUBGROUP RMSE ANALYSIS
# ------------------------------------------------------------

subgroup_data = pd.DataFrame({
    "city": test_features["city"].reset_index(drop=True),
    "distance_band": (
        test_features["distance_band"]
        .astype("object")
        .fillna("missing")
        .reset_index(drop=True)
    ),
    "distance_status": np.where(
        test_distance_missing,
        "Missing",
        "Available"
    ),
    
    "distance_km": pd.to_numeric(
        raw_test["distance_km"],
        errors="coerce"
    ).reset_index(drop=True),
    
    "actual": np.asarray(y_test_final),
    "predicted": np.asarray(test_predictions)
})

assert len(subgroup_data) == len(test_predictions)


def calculate_group_rmse(data, group_column):

    results = []

    for group_name, group in data.groupby(group_column):

        rmse = np.sqrt(
            mean_squared_error(
                group["actual"],
                group["predicted"]
            )
        )

        results.append({
            group_column: group_name,
            "rows": len(group),
            "rmse": rmse
        })

    return pd.DataFrame(results)


# ============================================================
# TASK 7: RESIDUAL AND SEGMENT ANALYSIS
# ============================================================

# 1. Calculate residuals
# Residual = Actual - Predicted

subgroup_data["residual"] = (
    subgroup_data["actual"] - subgroup_data["predicted"]
)

subgroup_data["absolute_error"] = (
    subgroup_data["residual"].abs()
)

# 2. Overall residual statistics

print("\nOVERALL TEST RESIDUAL ANALYSIS")

print(
    "Residual Mean:",
    round(subgroup_data["residual"].mean(), 6)
)

print(
    "Residual Standard Deviation:",
    round(subgroup_data["residual"].std(), 6)
)

# 3. City-wise RMSE

city_rmse = calculate_group_rmse(
    subgroup_data,
    "city"
)

print("\nCITY-WISE RMSE")
print(city_rmse.to_string(index=False))

# 4. Three distance bands
# Short: <= 2 km
# Medium: > 2 and <= 5 km
# Long: > 5 km

subgroup_data["distance_band_3"] = pd.cut(
    subgroup_data["distance_km"],
    bins=[-np.inf, 2, 5, np.inf],
    labels=["short", "medium", "long"]
)

distance_data = subgroup_data.dropna(
    subset=["distance_band_3"]
).copy()

distance_rmse = calculate_group_rmse(
    distance_data,
    "distance_band_3"
)

print("\nTHREE DISTANCE-BAND RMSE")
print(distance_rmse.to_string(index=False))

# 5. Residual standard deviation by distance band

distance_residual_std = (
    distance_data.groupby("distance_band_3", observed=False)
    ["residual"]
    .std()
    .reset_index(name="residual_std")
)

print("\nDISTANCE-BAND RESIDUAL STANDARD DEVIATION")
print(distance_residual_std.to_string(index=False))

# 6. Missing vs available distance RMSE

missing_distance_rmse = calculate_group_rmse(
    subgroup_data,
    "distance_status"
)

print("\nMISSING VS AVAILABLE DISTANCE RMSE")
print(missing_distance_rmse.to_string(index=False))

# 7. Residual statistics by distance availability

distance_status_analysis = (
    subgroup_data.groupby("distance_status")
    .agg(
        rows=("residual", "size"),
        residual_mean=("residual", "mean"),
        residual_std=("residual", "std")
    )
    .reset_index()
)

print("\nMISSING VS AVAILABLE RESIDUAL ANALYSIS")
print(distance_status_analysis.to_string(index=False))

# 8. Final consistency checks

print("\nTASK 7 DATA CHECKS")

print("Total test rows:", len(subgroup_data))
print(
    "Available distance rows:",
    subgroup_data["distance_km"].notna().sum()
)
print(
    "Missing distance rows:",
    subgroup_data["distance_km"].isna().sum()
)

assert len(subgroup_data) == len(test_predictions)
assert (
    subgroup_data["distance_km"].isna().sum()
    == test_distance_missing.sum()
)

print("\nTASK 7 ANALYSIS COMPLETED SUCCESSFULLY")


# ------------------------------------------------------------
# 13. ADD EXACTLY ONE FINAL ROW TO EXPERIMENT LOG
# ------------------------------------------------------------

experiment_rows.append({
    "run_id": "FINAL",
    "model": best_model_name,
    "data_version": data_version,
    "params_json": json.dumps(best_params, sort_keys=True),
    "cv_rmse_mean": best_experiment["cv_rmse_mean"],
    "cv_rmse_std": best_experiment["cv_rmse_std"],
    "val_rmse": best_experiment["val_rmse"],
    "test_rmse": final_test_rmse,
    "test_mae": final_test_mae,
    "test_r2": final_test_r2,
    "notes": (
        "Selected using validation RMSE; "
        "refitted on full training data; "
        "test set evaluated once."
    )
})


# ------------------------------------------------------------
# 14. SAVE EXPERIMENT LOG
# ------------------------------------------------------------

Path("experiments").mkdir(
    parents=True,
    exist_ok=True
)

experiment_log = pd.DataFrame(
    experiment_rows,
    columns=log_columns
)

experiment_log.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

print("\nExperiment log saved.")


# ------------------------------------------------------------
# 15. VERIFY EXPERIMENT LOG REQUIREMENTS
# ------------------------------------------------------------

check_log = pd.read_csv(
    "experiments/experiment_log.csv"
)

assert len(check_log) >= 12

assert (check_log["run_id"] == "FINAL").sum() == 1

assert check_log["data_version"].nunique() == 1

assert check_log["data_version"].iloc[0] == data_version

assert check_log["data_version"].iloc[0] == data_version
assert len(data_version) == 64

non_final_rows = check_log[
    check_log["run_id"] != "FINAL"
]

final_rows = check_log[
    check_log["run_id"] == "FINAL"
]

assert non_final_rows[
    ["test_rmse", "test_mae", "test_r2"]
].isna().all().all()

assert final_rows[
    ["test_rmse", "test_mae", "test_r2"]
].notna().all().all()

assert check_log[
    ["run_id", "model", "data_version", "params_json",
     "cv_rmse_mean", "cv_rmse_std", "val_rmse",
     "test_rmse", "test_mae", "test_r2", "notes"]
].columns.tolist() == log_columns

print("\nEXPERIMENT LOG VERIFICATION")
print("Total runs:", len(check_log))
print("FINAL rows:", len(final_rows))
print("Same data hash in every row:", check_log["data_version"].nunique() == 1)
print("Non-FINAL test metrics empty:", non_final_rows[
    ["test_rmse", "test_mae", "test_r2"]
].isna().all().all())


# ------------------------------------------------------------
# 16. SAVE FINAL PIPELINE
# ------------------------------------------------------------

Path("models").mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    final_pipeline,
    "models/eta_pipeline.joblib",
    compress=3
)

print("\nFinal pipeline saved.")


# ------------------------------------------------------------
# 17. VERIFY MODEL SIZE AND SHA-256 HASH
# ------------------------------------------------------------

model_path = Path(
    "models/eta_pipeline.joblib"
)

model_size_bytes = model_path.stat().st_size

model_size_mb = model_size_bytes / (1024 * 1024)

model_hash = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

print("\nMODEL VERIFICATION")
print("Model size (MB):", model_size_mb)
print("Model SHA-256:", model_hash)

assert model_size_mb < 25, "Model file must be under 25 MB."


# ------------------------------------------------------------
# 18. LOAD SAVED MODEL AND PREDICT FIVE TEST ROWS
# ------------------------------------------------------------

loaded_pipeline = joblib.load(
    "models/eta_pipeline.joblib"
)

five_predictions = loaded_pipeline.predict(
    X_test.head(5)
)

print("\nFIVE TEST PREDICTIONS")
print(five_predictions)

assert len(five_predictions) == 5

print("\nTASK 6 COMPLETED SUCCESSFULLY.")
