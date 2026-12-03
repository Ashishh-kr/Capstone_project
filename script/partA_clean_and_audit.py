import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outlier, impute_train_test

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