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
