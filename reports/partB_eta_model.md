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