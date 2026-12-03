import pandas as pd
def clean_orders(df):
    
    missing_cols = ["distance_km","prep_time_min","rider_load","weather"]
    audit_log = []
    audit_log.append({
        "Stage": "Raw data",
        "Rows": len(df),
        "Missing cells": df[missing_cols].isna().sum().sum()
    })
    print("Before cleaning:")
    print(len(df))
    print("Missing values: ", df[missing_cols].isna().sum().sum())
    
    df = df.drop_duplicates(keep="first")
    audit_log.append({
        "Stage": "After Removing Duplcates",
        "Rows": len(df),
        "Missing cells": df[missing_cols].isna().sum().sum()
    })
    
    print("After removing duplicate")
    print(len(df))
    print("Missing values: ", df[missing_cols].isna().sum().sum())
    
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace("Bangalore","Bengaluru")
    df["weather"] = df["weather"].replace("NA",pd.NA)
    
    audit_log.append({
        "Stage": "After String Standardization",
        "Rows": len(df),
        "Missing cells": df[missing_cols].isna().sum().sum()
    })
    
    print("After string standardisation:")
    print("Rows:", len(df))
    print("Missing values:", df[missing_cols].isna().sum().sum())
    
    df["order_value_inr"] = (df["order_value_inr"].str.replace("INR ","",regex=False).str.replace(",","",regex=False).astype(float))
    
    year_first = df["order_ts"].str.contains("-",na=False)
    day_first = df["order_ts"].str.contains("/",na=False)
    
    df.loc[year_first, "order_ts"] = pd.to_datetime(df.loc[year_first,"order_ts"],format="%Y-%m-%d %H:%M")
    df.loc[day_first, "order_ts"] = pd.to_datetime(df.loc[day_first,"order_ts"],format="%d/%m/%Y %H:%M")
    df["order_ts"] = pd.to_datetime(df["order_ts"])
    audit_log.append({
        "Stage": "After type Correction",
        "Rows": len(df),
        "Missing cells": df[missing_cols].isna().sum().sum()
    })
    
    print("Order timestamp dtype:",df["order_ts"].dtype)
    print(df["order_ts"].head())
    
    df = df[(df["items"] != 0) & ((df["distance_km"] >= 0) | (df["distance_km"].isna()))]
    
    audit_log.append({
        "Stage": "After Removing Impossible Values",
        "Rows": len(df),
        "Missing cells": df[missing_cols].isna().sum().sum()
    })
    print("After removing impossible values:")
    print("Rows:", len(df))
    print("Missing values:", df[missing_cols].isna().sum().sum())
    
    audit_df = pd.DataFrame(audit_log)
    headers = ["Stage","Rows","Missing cells"]
    lines = [
        "|" + "|".join(headers) + "|",
        "| --- | ---:  |---:  |"
    ]
    
    for record in audit_log:
        lines.append(
            "|" + "|".join(str(record[col]) for col in headers) + " |"
        )
        
    with open("reports/partA_data_audit.md","w", encoding='utf-8') as f:
        f.write("\n".join(lines))
    return df

def flag_outlier(train, test):
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    
    iqr = q3 - q1
    lower_fence = q1 - 1.5*iqr
    upper_fence = q3 + 1.5*iqr
    
    train = train.copy()
    test = test.copy()
    
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_fence) | 
        (train["order_value_inr"] > upper_fence)
    ).astype(int)
    
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_fence) |
        (test["order_value_inr"] > upper_fence)
    ).astype(int)
    
    print("train outliers ",train["is_value_outlier"].sum())
    print("test outliers ",test["is_value_outlier"].sum())
    
    return train, test
 
def impute_train_test(train,test):
    train = train.copy()
    test = test.copy()
    
    numeric_cols = ["distance_km","prep_time_min","rider_load"]
    medians = train[numeric_cols].median()
    
    train[numeric_cols] = train[numeric_cols].fillna(medians)
    test[numeric_cols] = test[numeric_cols].fillna(medians)
    
    weather_mode = train["weather"].mode()[0]
    
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)
    
    assert train[["distance_km","prep_time_min","rider_load","weather"]].isna().sum().sum() ==  0
    assert test[["distance_km","prep_time_min","rider_load","weather"]].isna().sum().sum() == 0
    
    return train, test
