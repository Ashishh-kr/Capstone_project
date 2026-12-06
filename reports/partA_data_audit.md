|Stage|Rows|Missing cells|
| --- | ---:  |---:  |
|Raw data|12400|1245 |
|After Removing Duplcates|12000|1200 |
|After String Standardization|12000|1440 |
|After type Correction|12000|1440 |
|After Removing Impossible Values|11960|1437 |

## Part A — Task 7: Training-Only EDA and Data Quality Assessment

### 1. Skewness Analysis

Skewness was calculated using training data only.

| Feature | Skewness Before Log Transform | Skewness After Log Transform |
|---|---:|---:|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

**Observation:**
- Delivery time was moderately right-skewed before transformation.
- Order value was highly right-skewed.
- Log transformation significantly reduced skewness in both features.
- Delivery time became approximately symmetric after transformation.

### 2. Correlation Analysis

Correlation was calculated using training data only.

The top three features positively correlated with `delivery_time_min` are:

| Feature | Correlation |
|---|---:|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

**Observations:**
- `distance_km` has the strongest positive correlation with delivery time.
- `prep_time_min` has a moderate positive correlation.
- `rider_load` has a weak positive correlation.
- As distance increases, delivery time generally tends to increase.

**Note:** The target variable itself and its log-transformed version were excluded from the top-feature interpretation.

### 3. Data Quality Assessment

The following quality checks were performed on the raw dataset after removing exact duplicates.

| Dimension | Identified Defect | Affected Rows | Cleaning Action |
|---|---|---:|---|
| Accuracy | Zero items or negative distance | 40 | Removed impossible records |
| Completeness | Missing values and text "NA" | 1,382 | Converted blanks and "NA" to missing; applied imputation |
| Consistency | Inconsistent city names | 1,438 | Removed extra spaces, standardized capitalization, mapped Bangalore to Bengaluru |
| Consistency | Alternate date format | 2,400 | Parsed both date formats into datetime |
| Consistency | Non-numeric order value formatting | 1,200 | Removed currency formatting and converted values to numeric |
| Timeliness | No timeliness defects found | 0 | No correction required |

**Additional Observations:**
- The dataset contains orders from January 1, 2026 to April 30, 2026.
- Missing-value and text "NA" counts overlap by 23 rows; therefore, 1,382 represents unique affected rows.
- Counts across different quality defects may overlap and should not be added to calculate total affected rows.