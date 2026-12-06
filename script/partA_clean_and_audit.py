import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outlier, impute_train_test
import numpy as np
from scipy.stats import shapiro
from scipy.stats import mannwhitneyu
from scipy.stats import kruskal
from scipy.stats import chi2_contingency
from scipy.stats import t

df = pd.read_csv("data/orders.csv",keep_default_na=False,na_values=[""])
cleaned_df = clean_orders(df)
assert not cleaned_df.duplicated().any()
print(cleaned_df["city"].nunique())
assert cleaned_df["city"].nunique() == 5
assert (cleaned_df["items"] >= 1).all()
assert ((cleaned_df["distance_km"] > 0) | (cleaned_df["distance_km"].isna())).all()
assert cleaned_df["order_value_inr"].dtype in ["float64","int64"]
assert not cleaned_df["order_ts"].isna().any()
start_date = pd.Timestamp("2026-01-01 00:00")
end_date = pd.Timestamp("2026-04-30 23:59")
assert cleaned_df["order_ts"].between(start_date,end_date).all()
print("clean rows", len(cleaned_df))


train, test = train_test_split(
    cleaned_df,
    test_size=0.2,
    random_state=42,
    stratify=cleaned_df["cancelled"]
)
train, test = flag_outlier(train,test)
train.to_csv("data/train.csv", index= False)
test.to_csv("data/test.csv", index= False)

train, test = impute_train_test(train,test)
train.to_csv("data/train_imputed.csv",index=False)
test.to_csv("data/test_imputed.csv",index=False)

train_imputed = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

order_restaurants = pd.merge(
    train_imputed,
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

customer_city_drop = customers.drop(columns=["city"])
final_df = pd.merge(
    order_restaurants,
    customer_city_drop,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)
assert (final_df["_merge_restaurant"] != "left_only").all()
assert (final_df["_merge_customer"] != "left_only").all()

city_weather_summary = final_df.groupby(
    ["city","weather"]
).agg(
    avg_delivery_time = ("delivery_time_min","mean"),
    order_count = ("order_id", "count"),
    cancellation_rate = ("cancelled","mean")
).reset_index()

print(city_weather_summary)
city_late_delivery = final_df.groupby("city").agg(
    late_delivery_percent = (
        "delivery_time_min",
        lambda s: (s > 60).mean()*100
    )
).reset_index()

print(city_late_delivery)

delivery_time_numpy = final_df["delivery_time_min"].to_numpy()
cities_numpy = final_df["city"].to_numpy()
weather_numpy = final_df["weather"].to_numpy()

late_mask = delivery_time_numpy > 60

unique_cities = np.unique(cities_numpy)
numpy_city_late_percent = {}
for city in unique_cities:
    city_mask = cities_numpy == city
    late_percent = late_mask[city_mask].mean()*100
    numpy_city_late_percent[city] = late_percent

print(numpy_city_late_percent)

unique_weather = np.unique(weather_numpy)

mean_delivery_matrix = np.zeros(
    (len(unique_cities),len(unique_weather))
)

for i, city in enumerate(unique_cities):
    for j, condition in enumerate(unique_weather):
        mask = (cities_numpy == city) & (weather_numpy == condition)
        mean_delivery_matrix[i,j] = delivery_time_numpy[mask].mean()

print(mean_delivery_matrix)

pandas_metrix = city_weather_summary.pivot(
    index="city",
    columns="weather",
    values="avg_delivery_time"
).reindex(
    index=unique_cities,
    columns=unique_weather
).to_numpy()

print(pandas_metrix)

difference = np.abs(mean_delivery_matrix - pandas_metrix)

max_difference = np.max(difference)

assert max_difference < 1e-6

print("Delivery_time_skew: ", train_imputed["delivery_time_min"].skew())
print("Order value skew: ", train_imputed["order_value_inr"].skew())

print("Minimum order value:",train_imputed["order_value_inr"].min())

train_imputed["delivery_time_log"] = np.log1p(train_imputed["delivery_time_min"])
train_imputed["order_value_log"] = np.log1p(train_imputed["order_value_inr"])

print("Delivery time skewness after log:",train_imputed["delivery_time_log"].skew())

print("Order value skewness after log:",train_imputed["order_value_log"].skew())

numeric_df = train_imputed.select_dtypes(include="number")

correlations = numeric_df.corr()["delivery_time_min"]
print(correlations.sort_values(ascending=False))

quality_raw = pd.read_csv("data/orders.csv", keep_default_na=False,na_values=[""])
quality_raw = quality_raw.drop_duplicates()
quality_raw["items"] = pd.to_numeric(quality_raw["items"],errors="coerce")
quality_raw["distance_km"] = pd.to_numeric(quality_raw["distance_km"],errors="coerce")

accuracy_mask = (
    (quality_raw["items"] == 0) |
    (quality_raw["distance_km"] < 0)
)
print(accuracy_mask.sum())

completeness_cols = ["distance_km","prep_time_min","rider_load","weather"]

missing_mask = quality_raw[completeness_cols].isna().any(axis=1)
text_na_mask = (
    quality_raw["weather"].astype(str).str.strip().str.upper() == "NA"
)

completeness_mask = missing_mask | text_na_mask

print("Rows with missing values:", missing_mask.sum())
print("Rows with text NA:", text_na_mask.sum())
print("Total affected rows:", completeness_mask.sum())

city_values = quality_raw["city"].dropna().unique()
print("Unique city values:", len(city_values))
print(city_values)
print("Raw date examples:")
print(quality_raw["order_ts"].head(10))

date_text = quality_raw["order_ts"].astype(str).str.strip()
alternate_date_mask =date_text.str.match(
    r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}"
)

print("Rows using DD/MM/YYYY format:", alternate_date_mask.sum())

print(quality_raw["order_value_inr"].head(10))

order_value_text = quality_raw["order_value_inr"].astype(str).str.strip()

order_value_mask = ~order_value_text.str.match(
    r"^\d+(\.\d+)?$"
)

print("Rows with non-numeric formatting:", order_value_mask.sum())

city_clean = (
    quality_raw["city"]
    .astype(str)
    .str.strip()
    .str.title()
    .replace({"Bangalore": "Bengaluru"})
)

city_mask = quality_raw["city"] != city_clean

print("Rows with inconsistent city names:", city_mask.sum())

print("Earliest order date:", pd.to_datetime(
    quality_raw["order_ts"],
    dayfirst=True,
    errors="coerce"
).min())

print("Latest order date:", pd.to_datetime(
    quality_raw["order_ts"],
    dayfirst=True,
    errors="coerce"
).max())

clear_sample = train_imputed.loc[
    train_imputed["weather"] == "clear",
    "delivery_time_min"
].sample(n=500, random_state=7)

rain_sample = train_imputed.loc[
    train_imputed["weather"] == "rain",
    "delivery_time_min"
].sample(n=500, random_state=7)

clear_stat, clear_p = shapiro(clear_sample)
rain_stat, rain_p = shapiro(rain_sample)

print("W statistic:", clear_stat)
print("p-value:", clear_p)

print("W statistic:", rain_stat)
print("p-value:", rain_p)

u_stat, mw_p = mannwhitneyu(
    clear_sample,
    rain_sample,
    alternative="two-sided"
)

print("Mann-Whitney U statistic:", u_stat)
print("p-value:", mw_p)

city_groups = [
    group["delivery_time_min"] for city, group in train_imputed.groupby("city")
]

h_stats, kw_p = kruskal(*city_groups)
print("Kruskal-Wallis H statistic:", h_stats)
print("p-value:", kw_p)

observed = pd.crosstab(
    train_imputed["payment_mode"],
    train_imputed["cancelled"]
)

chi2, p_value, dof, expected = chi2_contingency(observed)

expected_df = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("Expected frequencies:")
print(expected_df.round(2))

print("Chi-square statistic:", chi2)
print("p-value:", p_value)
print("Degrees of freedom:", dof)

delivery = train_imputed["delivery_time_min"]

mean_delivery = delivery.mean()
std_delivery = delivery.std()
n = len(delivery)

confidence = 0.95
alpha = 1 - confidence

critical_value = t.ppf(1 - alpha/2, df=n-1)

margin_error = critical_value * (std_delivery / (n ** 0.5))

lower = mean_delivery - margin_error
upper = mean_delivery + margin_error

print("Mean:", mean_delivery)
print("95% Confidence Interval:", lower, upper)

assert len(clear_sample) == 500
assert len(rain_sample) == 500

assert mw_p < 0.05
assert kw_p > 0.05
assert p_value < 0.05

assert lower < mean_delivery < upper