# Part B — Stage 1: Delivery-Time ETA Regression

## Task 1: Problem Framing and Baseline Model

### Problem framing

The objective is to predict the delivery time shown to customers for each order.

- **Target variable:** `delivery_time_min`
- **Problem type:** Regression
- **Success metric:** Root Mean Squared Error (RMSE)
- **Baseline model:** Predict the training-set mean delivery time for every test order.

### Baseline results

| Metric | Result |
|---|---:|
| Training mean delivery time | 53.9166 minutes |
| Baseline test RMSE | 14.7496 minutes |
| Required final RMSE | 10.3247 minutes |

### Success criterion

The final model must reduce test RMSE by at least 30% compared with the baseline. Therefore, the final test RMSE must be at most 10.3247 minutes.

The baseline test RMSE is recorded as a reporting figure and will not be used for model selection or tuning.

## Task 2: Feature Engineering and Leakage Register

### 1. Feature Engineering

Implemented `build_features(df, freq_counts)` in `src/features.py`.

The function performs the following operations:

| Feature | Description |
|---|---|
| Restaurant join | Joins restaurant information using `restaurant_id` |
| hour | Extracts hour from `order_ts` |
| is_peak_hour | Flags orders placed between 19:00 and 21:00 |
| hour_sin | Sine-based cyclical hour encoding |
| hour_cos | Cosine-based cyclical hour encoding |
| restaurant_freq | Maps restaurant IDs to their training-set order counts; unseen IDs receive 0 |
| is_rain | Identifies both rain and heavy_rain conditions |
| distance_rain_interaction | Multiplies distance by the rain indicator |
| distance_band | Groups distances into short, medium, long and very_long categories |

Restaurant frequency counts are computed once using:

`train["restaurant_id"].value_counts().to_dict()`

These counts use no target information, so computing them once from the training set is acceptable. They are passed through `FunctionTransformer` using `kw_args`, ensuring the same counts are used when transforming new data.

### 2. Preprocessing Pipeline

A scikit-learn pipeline was created with feature engineering as its first step, followed by a `ColumnTransformer`.

- Numerical features: median imputation and `StandardScaler`.
- Categorical features: most-frequent imputation and `OneHotEncoder`.
- `OneHotEncoder(drop="first", handle_unknown="ignore")` is used for linear-family models.

All preprocessing steps are fitted on training data only. The test data is transformed using the already-fitted pipeline.

**Pipeline verification:**

| Dataset | Processed shape |
|---|---:|
| Training | (9568, 31) |
| Testing | (2392, 31) |

### 3. Linear Design Matrix Rank Check

The design matrix was checked after adding an intercept column.

| Measurement | Result |
|---|---:|
| Design matrix shape | (9568, 32) |
| Matrix rank | 31 |
| Expected full rank | 31 |
| Result | Passed |

The redundant `is_rain` feature was removed from the numerical preprocessing list because the encoded `weather` categories already represent the same information. The `is_rain` indicator remains in feature engineering because it is used to create `distance_rain_interaction`.

The resulting design matrix has full column rank, including the intercept.

### 4. Leakage Register

The following columns from `orders.csv` are excluded from the ETA model's direct feature set:

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier; not a predictive input |
| customer_id | Excluded | Raw customer identifier; not used as a direct feature |
| items | Excluded | Raw item text/list; no text feature engineering implemented |
| prep_time_min | Excluded | Actual preparation duration is not known when the customer places the order |
| rider_load | Excluded | Actual rider load is not assumed to be available at order-placement time |
| delivery_time_min | Excluded | Prediction target; including it would cause direct target leakage |
| cancelled | Excluded | Future order outcome; unavailable at prediction time |
| refund_issued | Excluded | Post-order outcome; unavailable at prediction time |
| is_value_outlier | Excluded | Data-audit indicator, not a serving-time input |

**Important serving-time decisions:**

- `prep_time_min` is excluded because actual preparation duration is only known after preparation.
- `rider_load` is excluded because the actual rider load is not assumed to be available when the initial ETA is displayed.
- Restaurant `avg_prep_min` is retained because it is historical restaurant-level information available before the order.

### 5. Conclusion

Feature engineering, preprocessing, and leakage checks have been implemented. The pipeline uses training-only fitted preprocessing and preserves the same transformations for test and future data. The linear design matrix passed the full-column-rank check.

## Task 3: Linear and Distance-Based Models

### 1. Model Evaluation

Two regression models were evaluated using 5-fold cross-validation on the training dataset.

Cross-validation configuration:
- Number of folds: 5
- Shuffle: True
- Random state: 42
- Evaluation metric: RMSE (minutes)

### 2. Linear Regression Results

| Fold | RMSE (minutes) |
|---|---:|
| 1 | 6.017 |
| 2 | 6.244 |
| 3 | 5.874 |
| 4 | 5.792 |
| 5 | 6.046 |
| **Mean** | **5.995** |

### 3. K-Nearest Neighbours Results

KNN was evaluated using odd values of k from 3 to 31.

| k | Mean CV RMSE |
|---:|---:|
| 3 | 8.136 |
| 5 | 7.740 |
| 7 | 7.535 |
| 9 | 7.442 |
| 11 | 7.391 |
| 13 | 7.362 |
| 15 | 7.365 |
| 17 | 7.376 |
| 19 | 7.378 |
| 21 | 7.398 |
| 23 | 7.409 |
| 25 | 7.422 |
| 27 | 7.431 |
| 29 | 7.442 |
| 31 | 7.454 |

The best KNN configuration was k = 13, with a mean CV RMSE of 7.362 minutes.

### 4. Model Comparison

| Model | Mean CV RMSE |
|---|---:|
| Linear Regression | 5.995 |
| KNN (k=13) | 7.362 |

Linear Regression achieved a lower cross-validation RMSE than KNN. Therefore, Linear Regression performed better in this initial model comparison.

### 5. Linear Regression Coefficient Analysis

The three largest coefficients by absolute magnitude were:

| Feature | Coefficient |
|---|---:|
| weather_heavy_rain | +13.784 |
| distance_km | +11.343 |
| weather_rain | +5.687 |

The numerical features were standardized before model fitting. Therefore, the distance coefficient represents the estimated change in delivery time for a one-standard-deviation increase in distance, keeping other features constant.

The baseline weather category was `clear`. The `weather_rain` coefficient of +5.687 means that rain is associated with approximately 5.687 additional delivery minutes compared with clear weather, holding other features constant.

A one-hot encoded category coefficient represents a difference relative to its baseline category, not an absolute effect.

### 6. Conclusion

Linear Regression achieved a mean cross-validation RMSE of 5.995 minutes, while the best KNN model achieved 7.362 minutes at k = 13.

These results indicate that Linear Regression performed better in the initial comparison. Final model selection and evaluation will follow the validation protocol, with the test dataset reserved for final evaluation.

## Task 4: Regularisation

### 1. Methodology

Ridge, Lasso and ElasticNet regression models were evaluated using 5-fold cross-validation.

A logarithmic grid of 10 alpha values was tested, ranging from 0.001 to 100.

The selection metric was mean cross-validation RMSE. The best alpha for each model was selected using GridSearchCV.

### 2. Regularisation Results

| Model | Best Alpha | Mean CV RMSE |
|---|---:|---:|
| Ridge | 2.154435 | 5.994514 |
| Lasso | 0.012915 | 5.990268 |
| ElasticNet | 0.001000 | 5.994213 |

Lasso achieved the lowest mean cross-validation RMSE of approximately 5.990 minutes.

### 3. Lasso Zero-Coefficient Analysis

Lasso produced exactly zero coefficients for 9 out of 30 features.

| Feature | Coefficient |
|---|---:|
| num__hour_sin | 0 |
| num__hour_cos | 0 |
| cat__city_Mumbai | 0 |
| cat__city_Pune | 0 |
| cat__payment_mode_cod | 0 |
| cat__payment_mode_wallet | 0 |
| cat__distance_band_medium | 0 |
| cat__distance_band_very_long | 0 |
| cat__price_tier_2 | 0 |

A zeroed one-hot dummy coefficient means that the model estimates no additional linear difference between that category and its baseline category, holding other features constant.

### 4. Ridge and ElasticNet Comparison

| Model | Exactly Zero Coefficients |
|---|---:|
| Ridge | 0 |
| Lasso | 9 |
| ElasticNet | 2 |

Ridge generally shrinks coefficients towards zero but does not force them to become exactly zero. Lasso uses an L1 penalty, which can force some coefficients to exactly zero and perform feature selection. ElasticNet combines L1 and L2 penalties.

### 5. Conclusion

Among the three regularised models, Lasso achieved the lowest mean cross-validation RMSE of 5.990 minutes with an alpha of 0.012915.

Lasso also removed 9 features by assigning their coefficients exactly zero. Ridge removed none, while ElasticNet removed 2.

These results show that Lasso achieved a small improvement in predictive performance while producing a simpler model.

### Task 5: Tree Ensembles

**ETA validation split**

The original training data was divided into an 80/20 random split using `train_test_split(test_size=0.2, random_state=42)`. The resulting ETA training set contained 7,654 rows and the validation set contained 1,914 rows. The original test set was kept separate.

**Random Forest Regressor**

A Random Forest Regressor was trained with 300 trees, bootstrap sampling and out-of-bag scoring enabled.

| Evaluation | R² |
|---|---:|
| Out-of-bag | 0.8103 |
| ETA validation | 0.8060 |
| Test (reporting only) | 0.8077 |

The OOB and validation scores are close, indicating similar performance across the two evaluation approaches.

**Top 5 Random Forest features**

Impurity-based importance:

| Feature | Importance |
|---|---:|
| distance_km | 0.584339 |
| avg_prep_min | 0.131106 |
| distance_rain_interaction | 0.073565 |
| distance_band_very_long | 0.034885 |
| order_value_inr | 0.023172 |

Permutation importance:

| Feature | Importance |
|---|---:|
| distance_km | 0.900669 |
| avg_prep_min | 0.201824 |
| distance_rain_interaction | 0.129289 |
| is_peak_hour | 0.041525 |
| weather_heavy_rain | 0.019670 |

The two importance methods can disagree because impurity-based importance measures reductions in impurity from tree splits, whereas permutation importance measures the decrease in validation performance when a feature is shuffled.

**XGBoost Regressor with Early Stopping**

XGBoost was trained using the same ETA training and validation split, with early stopping enabled using validation RMSE.

- Best iteration: 182
- Validation R²: 0.8156
- Test R² (reporting only): 0.8204

**Comparison and conclusion**

| Model | Validation R² | Test R² |
|---|---:|---:|
| Random Forest | 0.8060 | 0.8077 |
| XGBoost | 0.8156 | 0.8204 |

XGBoost achieved a slightly higher validation R² than Random Forest. Therefore, XGBoost performed better among these two tree ensemble models on the ETA validation split.


## Task 6: Validation, Hyperparameter Tuning and Experiment Tracking

### Experimental protocol

- Reused the ETA validation split created in Task 5.
- Training portion: 80% of the training data.
- Validation portion: 20% of the training data.
- Used 5-fold cross-validation for hyperparameter tuning.
- Test data was not used for model selection.

### Hyperparameter tuning

Two model families were tuned:

1. Ridge Regression: exhaustive Grid Search over 8 alpha values.
2. Random Forest: Randomized Search over 20 sampled configurations.

A total of 28 configurations were evaluated, followed by one FINAL experiment.

### Selected model

Ridge Regression was selected using the lowest validation RMSE.

Best parameter:
- alpha = 20

### Final performance

| Metric | Value |
|---|---:|
| CV RMSE Mean | 6.004946 |
| CV RMSE Std | 0.134867 |
| Validation RMSE | 6.014596 |
| Test RMSE | 6.116864 |
| Test MAE | 4.6543 |
| Test R² | 0.828 |

### Baseline comparison

Baseline Test RMSE: 14.749624

Final Test RMSE: 6.116864

The final model reduced RMSE by approximately 58.53% compared with the baseline and achieved the required 30% improvement target.

### Experiment tracking

All 29 experiments are recorded in `experiments/experiment_log.csv`.

The log contains exactly one FINAL row. Test metrics are recorded only in that row. All experiments share the same SHA-256 data version hash.

The final fitted pipeline is saved at:

`models/eta_pipeline.joblib`



## Task 7: Residual and Segment Analysis

### 1. Overall Test Residual Analysis

Residuals were calculated as:

`Residual = Actual Delivery Time - Predicted Delivery Time`

The overall test-set residual statistics were:

| Metric | Value (minutes) |
| :--- | ---: |
| Residual Mean | 0.015307 |
| Residual Standard Deviation | 6.118124 |

The residual mean is close to zero, indicating that the model has very little overall average prediction bias. The residual standard deviation shows the spread of prediction errors around their mean.

### 2. City-wise RMSE

The final model was evaluated separately across the five cities.

| City | Orders | RMSE (minutes) |
| :--- | ---: | ---: |
| Bengaluru | 518 | 5.873726 |
| Delhi | 450 | 5.986294 |
| Hyderabad | 426 | 5.889807 |
| Mumbai | 525 | 6.095005 |
| Pune | 473 | 6.698047 |

Pune has the highest RMSE, indicating comparatively weaker prediction performance in that city. Bengaluru has the lowest RMSE.

### 3. Distance-band-wise Error Analysis

For reporting, test orders were grouped into three distance bands using the following cut points:

- Short: distance ≤ 2 km
- Medium: distance > 2 km and ≤ 5 km
- Long: distance > 5 km

| Distance Band | Orders | RMSE (minutes) | Residual Std (minutes) |
| :--- | ---: | ---: | ---: |
| Short | 540 | 5.027196 | 5.017275 |
| Medium | 1,075 | 5.372969 | 5.372186 |
| Long | 686 | 6.191394 | 6.194387 |

Both RMSE and residual standard deviation increase across the distance bands. This indicates that prediction errors become more spread out for longer-distance deliveries.

### 4. Missing vs Available Distance Analysis

Orders with missing distance information were evaluated separately from orders with available distance information.

| Distance Status | Orders | RMSE (minutes) | Residual Mean (minutes) | Residual Std (minutes) |
| :--- | ---: | ---: | ---: | ---: |
| Available | 2,301 | 5.553967 | -0.038929 | 5.555038 |
| Missing | 91 | 14.266395 | 1.386696 | 14.277506 |

The model has substantially higher RMSE and residual standard deviation for orders with missing distance information.

The missing-distance group also has a positive residual mean, indicating a slight tendency to underpredict delivery time for this group.

### 5. Error Analysis and Business Interpretation

The residual and segment analysis highlights three important findings:

1. **Distance-related error:** Prediction error increases from short-distance to long-distance orders. Longer-distance deliveries therefore require more cautious ETA estimates.
2. **City-level variation:** Pune has the highest city-wise RMSE among the five evaluated cities. City-specific operating conditions may contribute to this difference.
3. **Missing distance information:** Orders with missing distance have substantially higher prediction error than orders with available distance information. These orders should be treated as lower-confidence ETA predictions.

From a business perspective, the platform should prioritise accurate distance collection and consider communicating less precise ETA estimates when distance information is unavailable.

### 6. Data Verification

The segment analysis covered the complete test dataset.

| Verification | Rows |
| :--- | ---: |
| Total test orders | 2,392 |
| Orders with available distance | 2,301 |
| Orders with missing distance | 91 |
| Orders assigned to the three distance bands | 2,301 |

The row counts reconcile correctly: 2,301 orders with available distance plus 91 orders with missing distance equal the complete test set of 2,392 orders.

**Conclusion:** The final ETA model performs reasonably well overall, but its prediction errors vary by city and delivery distance. Missing distance information is associated with substantially weaker prediction performance and should be treated as an important operational limitation.


## Task 8: Final Model Artifact and Verification

### 1. Saving the Final Pipeline

The final ETA prediction pipeline was saved using `joblib` at:

`models/eta_pipeline.joblib`

The saved pipeline includes feature engineering, preprocessing and the selected Ridge Regression model.

### 2. Artifact Verification

The saved model was loaded again using `joblib` and tested on five rows from `data/test.csv`.

| Verification | Result |
|---|---|
| Model file | `models/eta_pipeline.joblib` |
| File size | 0.003228 MB |
| Maximum permitted size | 25 MB |
| SHA-256 | `c07830c46f1ee225fd97c13d23031645330fb81a1a5861f319759fb1fd88f3ee` |
| Model reload | Successful |
| Five test predictions | Successfully generated |

The artifact is well below the required 25 MB size limit.

### 3. Security Consideration

A model file must never be loaded from an untrusted source. Joblib uses Python serialization, and loading a malicious or untrusted model file can execute arbitrary code.

### 4. Conclusion

The final ETA pipeline was successfully saved, its file size and SHA-256 hash were recorded, and the saved artifact was successfully reloaded and used to generate predictions on five test rows.