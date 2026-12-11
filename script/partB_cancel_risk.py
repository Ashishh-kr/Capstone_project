import pandas as pd 
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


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