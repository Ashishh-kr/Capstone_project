import pandas as pd 
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from src.features import build_features

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from sklearn.tree import DecisionTreeClassifier, export_text

import json
import os
import shap
import joblib

#TASK 9
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

target = "cancelled"

y_train = train[target]
y_test = test[target]

print("\nPOSITIVE CLASS: cancelled = 1")

print("\nTRAINING CLASS COUNTS")
print(y_train.value_counts().sort_index())

print("\nTEST CLASS COUNTS")
print(y_test.value_counts().sort_index())

#never cancell dummy classifier

X_train_dummy = np.zeros((len(y_train),1))
X_test_dummy = np.zeros((len(y_test),1))

dummy = DummyClassifier(strategy="constant",constant=0)
dummy.fit(X_train_dummy,y_train)

dummy_pred = dummy.predict(X_test_dummy)

dummy_acc = accuracy_score(y_test, dummy_pred)

print("\nNEVER-CANCELLED DUMMY CLASSIFIER")
print("Test accuracy:", dummy_acc)


no_skill_scores = np.full(len(y_test),y_test.mean())

no_skill_pr_auc = average_precision_score(
    y_test,
    no_skill_scores
)

print("\nNO-SKILL CLASSIFIER")
print("Test positive rate:", y_test.mean())
print("No-skill PR-AUC:", no_skill_pr_auc)

#TASK 10

leakage_features = [
    "refund_issued",
    "delivery_time_min"
]

X_train_leak = train[leakage_features]
X_test_leak = test[leakage_features]

leakage_model = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model",LogisticRegression(max_iter=1000))
])

leakage_model.fit(X_train_leak,y_train)

leakage_prob = leakage_model.predict_proba(
    X_test_leak,
)[:,1]

leakage_roc_auc = roc_auc_score(
    y_test,
    leakage_prob
)

print("\nTASK 10: LEAKAGE DEMONSTRATION")
print("Features used:", leakage_features)
print("Test ROC-AUC:", leakage_roc_auc)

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

all_features = numeric_features + categorical_features

freq_counts = train["restaurant_id"].value_counts()


features_builder = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer",SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer",SimpleImputer(strategy="most_frequent")),
                ("onehot",OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                ))
            ]),
            categorical_features
        )
    ]
)

models = {
    "Default Logistic Regression" : LogisticRegression(
        max_iter=2000
    ),
    "Class-weighted Logistic Regression" : LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )
}

result = {}

for model_name, classifier in models.items():
    pipeline = Pipeline([
        ("feature_builder",features_builder),
        ("preprocessor",preprocessor),
        ("classifier", classifier)
    ])
    
    pipeline.fit(train.drop(columns=[target]),y_train)
    
    predictions = pipeline.predict(test.drop(columns=[target]))
    
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()
    
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    
    manual_precision = tp / (tp + fp) if (tp + fp) else 0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0

    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if (manual_precision + manual_recall) else 0
    )
    
    assert np.isclose(precision, manual_precision)
    assert np.isclose(recall, manual_recall)
    assert np.isclose(f1, manual_f1)

    result[model_name] = pipeline

    print(f"\n{'=' * 55}")
    print(model_name)
    print("=" * 55)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Values:")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nLibrary Metrics:")
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    print("\nManual Metrics:")
    print("Precision:", manual_precision)
    print("Recall:", manual_recall)
    print("F1-score:", manual_f1)

    print("\nManual verification: PASSED")

default_model = result["Default Logistic Regression"]

five_predictions = default_model.predict(
    test.drop(columns=[target]).iloc[:5]
)

five_probabilities = default_model.predict_proba(
    test.drop(columns=[target]).iloc[:5]
)[:, 1]

five_orders = pd.DataFrame({
    "Actual Class": y_test.iloc[:5].values,
    "Predicted Class": five_predictions,
    "Cancellation Probability": five_probabilities
})

print("\nFIVE TEST ORDERS: DEFAULT LOGISTIC REGRESSION")
print(five_orders.to_string(index=False))

print("\nTASK 11 COMPLETED SUCCESSFULLY")



# ============================================================
# TASK 12: STRATIFIED 5-FOLD CROSS-VALIDATION
# ============================================================

# Calculate restaurant frequency separately inside each CV fold
class FoldFeatureBuilder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.freq_counts_ = X["restaurant_id"].value_counts().to_dict()
        return self

    def transform(self, X):
        return build_features(X, self.freq_counts_)


# Same preprocessing design, configurable one-hot drop
def make_preprocessor(drop_option):

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_features
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(
                        drop=drop_option,
                        handle_unknown="ignore"
                    ))
                ]),
                categorical_features
            )
        ]
    )


# Same stratified folds for all five models
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# XGBoost positive-class weight
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nXGBOOST scale_pos_weight:", scale_pos_weight)


# Model 1: Default Logistic Regression
default_logistic = Pipeline([
    ("features", FoldFeatureBuilder()),
    ("preprocessor", make_preprocessor("first")),
    ("model", LogisticRegression(max_iter=2000))
])


# Model 2: Class-weighted Logistic Regression
weighted_logistic = Pipeline([
    ("features", FoldFeatureBuilder()),
    ("preprocessor", make_preprocessor("first")),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])


# Model 3: Logistic Regression with SMOTE
# SMOTE is applied only to each training fold by ImbPipeline
smote_logistic = ImbPipeline([
    ("features", FoldFeatureBuilder()),
    ("preprocessor", make_preprocessor("first")),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=2000))
])


# Model 4: Random Forest with class weights
random_forest = Pipeline([
    ("features", FoldFeatureBuilder()),
    ("preprocessor", make_preprocessor(None)),
    ("model", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])


# Model 5: XGBoost with scale_pos_weight
xgboost_model = Pipeline([
    ("features", FoldFeatureBuilder()),
    ("preprocessor", make_preprocessor(None)),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])


# Collect all candidate models
candidate_models = {
    "Default Logistic Regression": default_logistic,
    "Class-weighted Logistic Regression": weighted_logistic,
    "Logistic Regression + SMOTE": smote_logistic,
    "Random Forest": random_forest,
    "XGBoost": xgboost_model
}


# Evaluation metrics
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}


# Use training data only for CV
X_cv = train.drop(columns=[target])

cv_results_list = []

for model_name, model in candidate_models.items():

    print(f"\nEvaluating: {model_name}")

    scores = cross_validate(
        model,
        X_cv,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    cv_results_list.append({
        "Model": model_name,
        "Mean Precision": scores["test_precision"].mean(),
        "Mean Recall": scores["test_recall"].mean(),
        "Mean F1": scores["test_f1"].mean(),
        "Mean PR-AUC": scores["test_pr_auc"].mean(),
        "PR-AUC Std": scores["test_pr_auc"].std(),
        "Mean ROC-AUC": scores["test_roc_auc"].mean()
    })

    print("Mean PR-AUC:", scores["test_pr_auc"].mean())
    print("PR-AUC Std:", scores["test_pr_auc"].std())


# Create and sort comparison table
cv_results_df = pd.DataFrame(cv_results_list)

cv_results_df = cv_results_df.sort_values(
    "Mean PR-AUC",
    ascending=False
).reset_index(drop=True)


print("\nTASK 12: FIVE-FOLD CROSS-VALIDATION RESULTS")
print(cv_results_df.to_string(index=False))


# Select best model using mean PR-AUC
best_model_name = cv_results_df.iloc[0]["Model"]

best_pr_auc = cv_results_df.iloc[0]["Mean PR-AUC"]
best_std = cv_results_df.iloc[0]["PR-AUC Std"]

print("\nBEST MODEL BY MEAN PR-AUC:", best_model_name)
print("Best mean PR-AUC:", best_pr_auc)
print("Best model PR-AUC standard deviation:", best_std)


# Identify models within one fold standard deviation of the best
near_ties = cv_results_df[
    (best_pr_auc - cv_results_df["Mean PR-AUC"]) < best_std
]

print("\nMODELS WITHIN ONE BEST-MODEL FOLD STD:")
print(
    near_ties[
        ["Model", "Mean PR-AUC", "PR-AUC Std"]
    ].to_string(index=False)
)

print("\nTASK 12 COMPLETED SUCCESSFULLY")


# ==========================================
# TASK 13: DECISION TREE AND PRUNING
# ==========================================

print("\nTASK 13: DECISION TREE AND PRUNING")

# 1. Unlimited-depth Decision Tree

tree_pipeline = Pipeline([
    ("feature_builder", features_builder),
    ("preprocessor", make_preprocessor(None)),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ))
])

tree_pipeline.fit(train.drop(columns=[target]), y_train)

tree_train_probabilities = tree_pipeline.predict_proba(
    train.drop(columns=[target])
)[:, 1]

tree_test_probabilities = tree_pipeline.predict_proba(
    test.drop(columns=[target])
)[:, 1]

tree_train_pr_auc = average_precision_score(
    y_train, tree_train_probabilities
)

tree_test_pr_auc = average_precision_score(
    y_test, tree_test_probabilities
)

print("\nUNPRUNED TREE")
print("Train PR-AUC:", tree_train_pr_auc)
print("Test PR-AUC:", tree_test_pr_auc)
print("Train-Test Gap:", tree_train_pr_auc - tree_test_pr_auc)


# 2. Pruned Decision Tree

pruned_tree_pipeline = Pipeline([
    ("feature_builder", features_builder),
    ("preprocessor", make_preprocessor(None)),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_leaf=20,
        random_state=42
    ))
])

pruned_tree_pipeline.fit(train.drop(columns=[target]), y_train)

pruned_train_probabilities = pruned_tree_pipeline.predict_proba(
    train.drop(columns=[target])
)[:, 1]

pruned_test_probabilities = pruned_tree_pipeline.predict_proba(
    test.drop(columns=[target])
)[:, 1]

pruned_train_pr_auc = average_precision_score(
    y_train, pruned_train_probabilities
)

pruned_test_pr_auc = average_precision_score(
    y_test, pruned_test_probabilities
)

print("\nPRUNED TREE")
print("Train PR-AUC:", pruned_train_pr_auc)
print("Test PR-AUC:", pruned_test_pr_auc)
print("Train-Test Gap:", pruned_train_pr_auc - pruned_test_pr_auc)


# 3. Manually calculate root Gini impurity

positive_ratio = (y_train == 1).mean()
negative_ratio = (y_train == 0).mean()

manual_gini = 1 - (
    positive_ratio ** 2 + negative_ratio ** 2
)

library_gini = pruned_tree_pipeline.named_steps[
    "classifier"
].tree_.impurity[0]

print("\nROOT GINI VERIFICATION")
print("Manual Gini:", manual_gini)
print("Library Gini:", library_gini)
print("Difference:", abs(manual_gini - library_gini))

assert abs(manual_gini - library_gini) < 1e-9

print("Gini verification passed!")


# 4. Print pruned tree rules

pruned_preprocessor = pruned_tree_pipeline.named_steps["preprocessor"]

feature_names = pruned_preprocessor.get_feature_names_out()

tree_rules = export_text(
    pruned_tree_pipeline.named_steps["classifier"],
    feature_names=list(feature_names),
    max_depth=4
)

print("\nPRUNED TREE RULES")
print(tree_rules)

print("\nTASK 13 COMPLETED SUCCESSFULLY")



# ==========================================
# TASK 14: THRESHOLD TUNING
# ==========================================

print("\nTASK 14: THRESHOLD TUNING")

# 1. Select class-weighted Logistic Regression
selected_model = result["Class-weighted Logistic Regression"]

# 2. Generate Out-of-Fold probabilities
oof_probabilities = np.zeros(len(y_train))

for train_indices, valid_indices in cv.split(
    train.drop(columns=[target]), y_train
):
    fold_train = train.iloc[train_indices]
    fold_valid = train.iloc[valid_indices]

    fold_y_train = y_train.iloc[train_indices]

    fold_model = Pipeline([
        ("feature_builder", features_builder),
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ])

    fold_model.fit(
        fold_train.drop(columns=[target]),
        fold_y_train
    )

    oof_probabilities[valid_indices] = (
        fold_model.predict_proba(
            fold_valid.drop(columns=[target])
        )[:, 1]
    )

print("OOF probabilities generated:", len(oof_probabilities))


# 3. Evaluate thresholds from 0.05 to 0.95
threshold_results = []

for threshold in np.arange(0.05, 0.951, 0.01):

    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        oof_predictions,
        labels=[0, 1]
    ).ravel()

    cost_per_1000 = (
        (120 * fn + 15 * fp) / len(y_train)
    ) * 1000

    threshold_results.append({
        "threshold": round(threshold, 2),
        "cost_per_1000": cost_per_1000,
        "precision": precision_score(
            y_train, oof_predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, oof_predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


threshold_results_df = pd.DataFrame(threshold_results)

best_threshold_row = threshold_results_df.loc[
    threshold_results_df["cost_per_1000"].idxmin()
]

best_threshold = float(best_threshold_row["threshold"])

print("\nBEST THRESHOLD")
print(best_threshold_row)


# 4. Fit selected model on complete training data
selected_model.fit(
    train.drop(columns=[target]),
    y_train
)

# 5. Evaluate default threshold and tuned threshold on test data
test_probabilities = selected_model.predict_proba(
    test.drop(columns=[target])
)[:, 1]

default_predictions = (
    test_probabilities >= 0.50
).astype(int)

tuned_predictions = (
    test_probabilities >= best_threshold
).astype(int)


def calculate_business_cost(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    cost = (
        (120 * fn + 15 * fp) / len(actual)
    ) * 1000

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost_per_1000": cost,
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        )
    }


default_test_results = calculate_business_cost(
    y_test, default_predictions
)

tuned_test_results = calculate_business_cost(
    y_test, tuned_predictions
)

print("\nDEFAULT THRESHOLD (0.50)")
print(default_test_results)

print("\nTUNED THRESHOLD")
print("Threshold:", best_threshold)
print(tuned_test_results)


# 6. Save selected threshold
os.makedirs("models", exist_ok=True)

with open("models/cancel_threshold.json", "w") as file:
    json.dump({
        "selected_model": "Class-weighted Logistic Regression",
        "threshold": best_threshold,
        "false_negative_cost": 120,
        "false_positive_cost": 15
    }, file, indent=4)

print("\nThreshold saved to models/cancel_threshold.json")

print("\nTASK 14 COMPLETED SUCCESSFULLY")



# ==========================================
# TASK 15: SHAP EXPLAINABILITY
# ==========================================

print("\nTASK 15: SHAP EXPLAINABILITY")

# 1. Train XGBoost separately for SHAP explanations

xgb_shap_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_shap_pipeline = Pipeline([
    ("feature_builder", features_builder),
    ("preprocessor", make_preprocessor(None)),
    ("classifier", xgb_shap_model)
])

xgb_shap_pipeline.fit(
    train.drop(columns=[target]),
    y_train
)

print("XGBoost model trained for SHAP.")


# 2. Transform test data using fitted preprocessing

x_test_raw = test.drop(columns=[target])

x_test_features = (
    xgb_shap_pipeline.named_steps["feature_builder"]
    .transform(x_test_raw)
)

x_test_transformed = (
    xgb_shap_pipeline.named_steps["preprocessor"]
    .transform(x_test_features)
)

feature_names = (
    xgb_shap_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)


# 3. Calculate SHAP values

explainer = shap.TreeExplainer(
    xgb_shap_pipeline.named_steps["classifier"]
)

shap_values = explainer.shap_values(
    x_test_transformed
)

shap_values = np.asarray(shap_values)

# Handle binary classification output shape
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

base_value = float(
    np.asarray(explainer.expected_value).reshape(-1)[0]
)

print("SHAP values calculated.")


# 4. Global feature importance: Top 5

mean_absolute_shap = np.abs(shap_values).mean(axis=0)

global_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_absolute_shap
})

global_importance = global_importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

print("\nTOP 5 GLOBAL FEATURES")
print(global_importance.head(5).to_string(index=False))


# 5. Select three test orders by predicted risk

xgb_shap_probabilities = (
    xgb_shap_pipeline.predict_proba(x_test_raw)[:, 1]
)

risk_order = np.argsort(xgb_shap_probabilities)

selected_orders = {
    "Highest Risk": int(risk_order[-1]),
    "Median-ish Risk": int(risk_order[len(risk_order) // 2]),
    "Lowest Risk": int(risk_order[0])
}


# 6. Explain each selected order

xgb_raw_outputs = (
    xgb_shap_pipeline.named_steps["classifier"].predict(
        x_test_transformed,
        output_margin=True
    )
)

for order_label, order_index in selected_orders.items():

    print("\n" + "=" * 55)
    print(order_label)
    print("=" * 55)

    order_shap = shap_values[order_index]

    order_probability = xgb_shap_probabilities[order_index]
    raw_output = xgb_raw_outputs[order_index]

    print("Test row index:", order_index)
    print("Actual cancellation:", int(y_test.iloc[order_index]))
    print("Predicted cancellation probability:", order_probability)
    print("Base value:", base_value)
    print("Raw model output (margin):", raw_output)

    # Top 3 feature contributions
    top_three_indices = np.argsort(
        np.abs(order_shap)
    )[-3:][::-1]

    print("\nTOP 3 FEATURE CONTRIBUTIONS")

    for feature_index in top_three_indices:

        feature_name = feature_names[feature_index]
        contribution = order_shap[feature_index]

        if contribution > 0:
            direction = "increases cancellation score"
        else:
            direction = "decreases cancellation score"

        print(
            f"{feature_name}: {contribution:.6f} "
            f"({direction})"
        )

    # Plain-language explanation
    strongest_index = top_three_indices[0]
    strongest_feature = feature_names[strongest_index]
    strongest_contribution = order_shap[strongest_index]

    if strongest_contribution > 0:
        explanation = "increased"
    else:
        explanation = "decreased"

    print(
        f"Explanation: {strongest_feature} had the strongest "
        f"contribution and {explanation} this order's "
        f"cancellation score."
    )

    # 7. SHAP additivity verification
    reconstructed_output = base_value + np.sum(order_shap)

    difference = abs(
        reconstructed_output - raw_output
    )

    print("\nSHAP ADDITIVITY VERIFICATION")
    print("Base + SHAP contributions:", reconstructed_output)
    print("Raw model output:", raw_output)
    print("Absolute difference:", difference)

    assert difference < 1e-4, (
        f"SHAP additivity failed for {order_label}"
    )

    print("Additivity verification passed!")


print("\nTASK 15 COMPLETED SUCCESSFULLY")



# ==========================================
# TASK 16: FINAL CANCELLATION PIPELINE
# ==========================================

print("\nTASK 16: FINAL CANCELLATION PIPELINE")

# 1. Create final pipeline

cancel_pipeline = Pipeline([
    ("feature_builder", features_builder),
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

# 2. Fit on complete training data

cancel_pipeline.fit(
    train.drop(columns=[target]),
    y_train
)

print("Final cancellation pipeline trained.")


# 3. Save pipeline

os.makedirs("models", exist_ok=True)

pipeline_path = "models/cancel_pipeline.joblib"

joblib.dump(cancel_pipeline, pipeline_path)

print("Pipeline saved:", pipeline_path)


# 4. Verify model size

pipeline_size_mb = os.path.getsize(pipeline_path) / (1024 * 1024)

print("Pipeline size (MB):", pipeline_size_mb)

assert pipeline_size_mb < 25, (
    "Pipeline exceeds the 25 MB size limit."
)

print("Model size verification passed!")


# 5. Reload saved pipeline

loaded_cancel_pipeline = joblib.load(pipeline_path)

print("Saved pipeline loaded successfully.")


# 6. Verify predictions after reloading

original_probabilities = cancel_pipeline.predict_proba(
    test.drop(columns=[target])
)[:, 1]

loaded_probabilities = loaded_cancel_pipeline.predict_proba(
    test.drop(columns=[target])
)[:, 1]

prediction_difference = np.max(
    np.abs(original_probabilities - loaded_probabilities)
)

print("Maximum prediction difference:", prediction_difference)

assert prediction_difference < 1e-12

print("Reloaded pipeline prediction verification passed!")


# 7. Verify feature builder is the first pipeline step

assert list(cancel_pipeline.named_steps.keys())[0] == "feature_builder"

print("Feature builder first-step verification passed!")


# 8. Verify threshold artifact exists

assert os.path.exists("models/cancel_threshold.json")

print("Cancellation threshold artifact verified.")

print("\nTASK 16 COMPLETED SUCCESSFULLY")
