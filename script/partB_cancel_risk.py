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