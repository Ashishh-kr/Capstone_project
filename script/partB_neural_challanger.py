import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from torch.utils.data import TensorDataset, DataLoader


torch.manual_seed(7)
np.random.seed(7)
target = "cancelled"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=[target])
y_train = train[target].to_numpy(dtype=np.float32)

X_test = test.drop(columns=[target])
y_test = test[target].to_numpy(dtype=np.float32)

cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")

features_builder = cancel_pipeline.named_steps["feature_builder"]
preprocessor = cancel_pipeline.named_steps["preprocessor"]

X_train_feature =  features_builder.transform(X_train)
X_test_feature =  features_builder.transform(X_test)

X_train_processed = preprocessor.transform(X_train_feature)
X_test_processed = preprocessor.transform(X_test_feature)

if hasattr(X_train_processed,"toarray"):
    X_train_processed = X_train_processed.toarray()
    
if hasattr(X_test_processed,"toarray"):
    X_test_processed = X_test_processed.toarray()
    
X_train_processed = X_train_processed.astype(np.float32)
X_test_processed = X_test_processed.astype(np.float32)

input_dim = X_train_processed.shape[1]

class CancellationRiskNN(nn.Module):
    
    def __init__(self,input_dim):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim,64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.Linear(64,32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            
            nn.Linear(32,1),
        )
        
    def forward(self,x):
        return self.network(x).squeeze(1)
    

model = CancellationRiskNN(input_dim)

print("Training feature shape:", X_train_processed.shape)
print("Test feature shape:", X_test_processed.shape)
print("Input neurons:", input_dim)
print(model)

# Task 17: Parameter count verification

# Manual parameter count
manual_parameter_count = (
    (input_dim * 64 + 64) +  # First Linear layer
    (64 * 2) +               # First BatchNorm
    (64 * 32 + 32) +         # Second Linear layer
    (32 * 2) +               # Second BatchNorm
    (32 * 1 + 1)             # Output Linear layer
)

# PyTorch parameter count
pytorch_parameter_count = sum(
    p.numel() for p in model.parameters()
)

print("\nManual parameter count:", manual_parameter_count)
print("PyTorch parameter count:", pytorch_parameter_count)

assert manual_parameter_count == pytorch_parameter_count

print("Parameter count verification passed!")


# ==========================================
# TASK 18: LOSS FUNCTION AND OPTIMIZER
# ==========================================

# Calculate class imbalance weight using training data
negative_count = np.sum(y_train == 0)
positive_count = np.sum(y_train == 1)

pos_weight_value = negative_count / positive_count

pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32)

# Binary Cross Entropy with Logits Loss
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nTASK 18: LOSS AND OPTIMIZER")
print("Negative samples:", negative_count)
print("Positive samples:", positive_count)
print("Positive class weight:", pos_weight_value)
print("Loss function:", criterion)
print("Optimizer:", optimizer)

assert pos_weight_value > 1
assert isinstance(criterion, nn.BCEWithLogitsLoss)
assert isinstance(optimizer, torch.optim.Adam)

print("Task 18 verification passed!")



# ==========================================
# TASK 19: NEURAL NETWORK TRAINING LOOP
# ==========================================

print("\nTASK 19: TRAINING LOOP")

# 1. Stratified 80/20 training-validation split
X_train_part, X_val, y_train_part, y_val = train_test_split(
    X_train_processed,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Training subset:", X_train_part.shape)
print("Validation subset:", X_val.shape)

# 2. Convert NumPy arrays into PyTorch tensors
X_train_tensor = torch.tensor(X_train_part, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_part, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

# 3. Create training DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

# 4. Validation DataLoader
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False
)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

# Training configuration
num_epochs = 60
early_stopping_patience = 7

best_val_pr_auc = -float("inf")
epochs_without_improvement = 0

os.makedirs("models", exist_ok=True)
checkpoint_path = "models/cancel_nn_checkpoint.pt"

for epoch in range(num_epochs):

    model.train()
    total_train_loss = 0.0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * batch_X.size(0)

    average_train_loss = total_train_loss / len(train_dataset)

    # Validation
    model.eval()
    validation_probabilities = []
    validation_targets = []

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            logits = model(batch_X)
            probabilities = torch.sigmoid(logits)

            validation_probabilities.extend(probabilities.numpy())
            validation_targets.extend(batch_y.numpy())

    val_pr_auc = average_precision_score(
        validation_targets,
        validation_probabilities
    )

    # Update learning rate
    scheduler.step(val_pr_auc)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {average_train_loss:.4f} | "
        f"Validation PR-AUC: {val_pr_auc:.4f} | "
        f"LR: {optimizer.param_groups[0]['lr']:.6f}"
    )

    # Save best checkpoint
    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc
        epochs_without_improvement = 0

        torch.save(model.state_dict(), checkpoint_path)

        print("Best model checkpoint saved!")

    else:
        epochs_without_improvement += 1

    # Early stopping
    if epochs_without_improvement >= early_stopping_patience:

        print("Early stopping triggered!")
        break


# Load best model checkpoint
model.load_state_dict(
    torch.load(checkpoint_path, map_location="cpu", weights_only=True)
)

print("\nBest validation PR-AUC:", best_val_pr_auc)
print("Best model checkpoint:", checkpoint_path)
print("Training epochs completed:", epoch + 1)

print("TASK 20 COMPLETED SUCCESSFULLY")


# ============================================================
# TASK 21: NEURAL NETWORK VS STAGE 2 MODEL
# ============================================================

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Neural Network predictions on test data
model.eval()

X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32
)

with torch.no_grad():
    nn_logits = model(X_test_tensor)
    nn_test_probabilities = torch.sigmoid(nn_logits).numpy()

# 2. Stage 2 final model predictions
stage2_test_probabilities = cancel_pipeline.predict_proba(
    X_test
)[:, 1]

# 3. Threshold-independent comparison
nn_pr_auc = average_precision_score(
    y_test, nn_test_probabilities
)
stage2_pr_auc = average_precision_score(
    y_test, stage2_test_probabilities
)

nn_roc_auc = roc_auc_score(
    y_test, nn_test_probabilities
)
stage2_roc_auc = roc_auc_score(
    y_test, stage2_test_probabilities
)

print("\nTASK 21: TEST SET COMPARISON")
print("-" * 55)

print("Neural Network PR-AUC:", round(nn_pr_auc, 6))
print("Stage 2 Model PR-AUC:", round(stage2_pr_auc, 6))

print("Neural Network ROC-AUC:", round(nn_roc_auc, 6))
print("Stage 2 Model ROC-AUC:", round(stage2_roc_auc, 6))

# 4. Compare both models at the same threshold
comparison_threshold = 0.63

nn_predictions = (
    nn_test_probabilities >= comparison_threshold
).astype(int)

stage2_predictions = (
    stage2_test_probabilities >= comparison_threshold
).astype(int)

def evaluate_model(name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        actual, predicted, zero_division=0
    )
    recall = recall_score(
        actual, predicted, zero_division=0
    )
    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    business_cost = (
        (120 * fn + 15 * fp) / len(actual)
    ) * 1000

    print(f"\n{name}")
    print("TN:", tn, "| FP:", fp)
    print("FN:", fn, "| TP:", tp)
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1-score:", round(f1, 6))
    print("Cost per 1000 orders: ₹", round(business_cost, 2))


evaluate_model(
    "Neural Network",
    y_test,
    nn_predictions
)

evaluate_model(
    "Stage 2 Class-weighted Logistic Regression",
    y_test,
    stage2_predictions
)

print("\nTASK 21 COMPARISON COMPLETED")
