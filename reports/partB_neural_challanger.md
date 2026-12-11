# Stage 3: Neural Network Challenger

## Task 17: PyTorch Neural Network Architecture

A feed-forward neural network was implemented using PyTorch for cancellation-risk prediction.

### Architecture

The network uses the following architecture:

- Input layer: 30 features
- First hidden layer: 64 neurons
- Batch Normalization
- ReLU activation
- Second hidden layer: 32 neurons
- Batch Normalization
- ReLU activation
- Output layer: 1 neuron

The output layer produces a logit for binary classification.

### Parameter verification

- Input features: 30
- Total trainable parameters: 4,289
- Manually calculated parameter count matched the PyTorch parameter count.

The architecture was implemented using `torch.nn.Module`.

## Task 18: Loss Function and Optimizer

### Class imbalance

The training dataset contains:

| Class | Samples |
|---|---:|
| Non-cancelled (0) | 8,942 |
| Cancelled (1) | 626 |

The positive class is significantly underrepresented.

### Imbalance handling

The positive class weight was calculated as:

\[
pos\_weight = \frac{8942}{626} = 14.2843
\]

`BCEWithLogitsLoss` was used with this positive class weight to penalize incorrect positive-class predictions more heavily.

### Optimizer

Adam optimizer was used with:

- Learning rate: 0.001
- Loss function: `BCEWithLogitsLoss`
- Positive class weight: 14.2843

Task 18 verification passed successfully.

## Task 19: DataLoader and Training Loop

The training dataset was divided into training and validation subsets using an 80/20 stratified split.

| Subset | Shape |
|---|---:|
| Training | (7,654, 30) |
| Validation | (1,914, 30) |

PyTorch `TensorDataset` and `DataLoader` were used.

### Training configuration

- Batch size: 256
- DataLoader shuffle: True for training
- Validation shuffle: False
- Evaluation metric: PR-AUC
- Initial training run: 10 epochs

The training loop performed forward propagation, loss calculation, backpropagation and optimizer updates.

The initial training run achieved its best validation PR-AUC of 0.2094 at epoch 3.

Task 19 completed successfully.

## Task 20: Learning Rate Scheduler, Early Stopping and Checkpointing

The training loop was extended with:

- `ReduceLROnPlateau` learning-rate scheduler
- Early stopping patience: 7 epochs
- Best-model checkpointing
- Best checkpoint reload after training

### Training results

| Epoch | Training Loss | Validation PR-AUC | Learning Rate |
|---:|---:|---:|---:|
| 1 | 1.2527 | 0.1870 | 0.0010 |
| 2 | 1.1646 | 0.2000 | 0.0010 |
| 3 | 1.1251 | 0.2094 | 0.0010 |
| 4 | 1.0937 | 0.2091 | 0.0010 |
| 5 | 1.0681 | 0.2027 | 0.0010 |
| 6 | 1.0431 | 0.2024 | 0.0010 |
| 7 | 1.0236 | 0.2039 | 0.0005 |
| 8 | 0.9939 | 0.1916 | 0.0005 |
| 9 | 0.9800 | 0.1879 | 0.0005 |
| 10 | 0.9673 | 0.1925 | 0.0005 |

### Best model

- Best validation PR-AUC: 0.2094
- Best epoch: 3
- Learning rate reduced from 0.001 to 0.0005.
- Early stopping triggered after epoch 10.

The best model checkpoint was saved at:

`models/cancel_nn_checkpoint.pt`

The best checkpoint was successfully reloaded after training.

Task 20 completed successfully.

## Task 21: Neural Network vs Stage 2 Model

The trained neural network was evaluated on the held-out test dataset and compared with the final Stage 2 class-weighted Logistic Regression pipeline.

Both models were evaluated using the same test dataset.

### Threshold-independent metrics

| Metric | Neural Network | Stage 2 Logistic Regression |
|---|---:|---:|
| Test PR-AUC | 0.204659 | 0.229827 |
| Test ROC-AUC | 0.742648 | 0.755326 |

Stage 2 achieved higher PR-AUC and ROC-AUC than the neural network.

### Threshold-based comparison

Both models were evaluated at a common threshold of 0.63.

| Metric | Neural Network | Stage 2 Logistic Regression |
|---|---:|---:|
| TN | 1,926 | 1,889 |
| FP | 309 | 346 |
| FN | 88 | 78 |
| TP | 69 | 79 |
| Precision | 0.182540 | 0.185882 |
| Recall | 0.439490 | 0.503185 |
| F1-score | 0.257944 | 0.271478 |
| Cost per 1,000 orders | ₹6,352.42 | ₹6,082.78 |

### Business cost calculation

The business cost was calculated using:

- False Negative cost: ₹120
- False Positive cost: ₹15

\[
Cost/1000 = \frac{120FN + 15FP}{N}\times1000
\]

The Stage 2 model achieved a lower business cost than the neural network.

### Final conclusion

The PyTorch neural network was successfully implemented and evaluated as a challenger model.

However, it did not outperform the Stage 2 class-weighted Logistic Regression model on the held-out test dataset.

The Stage 2 model achieved:

- Higher test PR-AUC.
- Higher test ROC-AUC.
- Higher recall and F1-score at the common threshold.
- Lower business cost per 1,000 orders.

Therefore, the Stage 2 class-weighted Logistic Regression remains the preferred cancellation-risk model for this experiment.

## Stage 3 Summary

| Task | Description | Status |
|---|---|---|
| Task 17 | PyTorch neural network architecture | Completed |
| Task 18 | Loss function and class imbalance handling | Completed |
| Task 19 | DataLoader and training loop | Completed |
| Task 20 | Scheduler, early stopping and checkpointing | Completed |
| Task 21 | Comparison with Stage 2 model | Completed |

**Overall result:** All five Stage 3 tasks were executed successfully. The neural network was evaluated as a challenger, while the Stage 2 model retained better test performance.