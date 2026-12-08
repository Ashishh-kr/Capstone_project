
import pandas as pd
import numpy as np


def build_features(df, freq_counts):
    df = df.copy()
    
    restaurants = pd.read_csv("data/restaurants.csv")

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )

    df["order_ts"] = pd.to_datetime(df["order_ts"])
    df["hour"] = df["order_ts"].dt.hour

    df["is_peak_hour"] = df["hour"].between(19, 21).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["restaurant_freq"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )
    
    df["is_rain"] = (df["weather"].isin(["rain","heavy_rain"]).astype(int))
    df["distance_rain_interaction"] = (df["distance_km"] * df["is_rain"])
    
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0,2,5,10, np.inf],
        labels=["short","medium","long","very_long"],
        include_lowest=True
    )
    
    return df
