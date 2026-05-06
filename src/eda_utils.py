"""Utility functions for Exploratory Data Analysis."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import train


def load_data(data_path: str = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and bu_feat parquet files."""
    train = pd.read_parquet(f"{data_path}/train.parquet")
    test = pd.read_parquet(f"{data_path}/test.parquet")
    bu_feat = pd.read_parquet(f"{data_path}/bu_feat.parquet")

    train["day_id"] = pd.to_datetime(train["day_id"])
    test["day_id"] = pd.to_datetime(test["day_id"])

    train = train.sort_values("day_id").reset_index(drop=True)
    test = test.sort_values("day_id").reset_index(drop=True)

    return train, test, bu_feat

def feature_eng_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Load data
    train, test, bu_feat = load_data()

    # Replace the aberrant value identified in the EDA
    # BU 30, Dpt 88, 2013-11-02: 1_000_000 -> series mean (423.77)
    target_mask = (
        (train["but_num_business_unit"] == 30) &
        (train["dpt_num_department"] == 88) &
        (train["day_id"] == pd.Timestamp("2013-11-02")))
    train.loc[target_mask, "turnover"] = 423.768093

    # Clip negative turnover values to zero (likely returns/corrections, not forecastable)
    neg_count = (train['turnover'] < 0).sum()
    train['turnover'] = train['turnover'].clip(lower=0)
    print(f"Clipped {neg_count} negative turnover values to 0")

    # Add week of year
    train['week_of_year'] = train['day_id'].dt.isocalendar().week

    # Add zone and region info
    train = train.merge(
        bu_feat[['but_num_business_unit', 'zod_idr_zone_dgr', 'but_region_idr_region']],
        on='but_num_business_unit', how='left'
    )

    test = test.merge(
        bu_feat[['but_num_business_unit', 'zod_idr_zone_dgr', 'but_region_idr_region']],
        on='but_num_business_unit', how='left'
    )
    
    # dept×zone average turnover (t-1 to avoid leakage)
    dz_weekly_avg = (
        train.groupby(['day_id', 'dpt_num_department', 'zod_idr_zone_dgr'])['turnover']
        .mean()
        .reset_index()
        .rename(columns={'turnover': 'dz_avg_current'})
        .sort_values('day_id')
    )

    dz_weekly_avg['dpt_zone_avg'] = (
        dz_weekly_avg.groupby(['dpt_num_department', 'zod_idr_zone_dgr'])['dz_avg_current'].shift(1)
    )
    # Cold start: fill with first available value
    dz_weekly_avg['dpt_zone_avg'] = dz_weekly_avg['dpt_zone_avg'].fillna(dz_weekly_avg['dz_avg_current'])
    dz_weekly_avg = dz_weekly_avg.drop(columns='dz_avg_current')

    train = train.merge(dz_weekly_avg, on=['day_id', 'dpt_num_department', 'zod_idr_zone_dgr'], how='left')


    # Add Fourier terms for yearly seasonality
    train['sin_year'] = np.sin(2 * np.pi * train['week_of_year'] / 52)
    train['cos_year'] = np.cos(2 * np.pi * train['week_of_year'] / 52)

    # Add 2nd harmonic
    train['sin_year_2'] = np.sin(4 * np.pi * train['week_of_year'] / 52)
    train['cos_year_2'] = np.cos(4 * np.pi * train['week_of_year'] / 52)

    # Add semestral Fourier terms
    train['sin_semi'] = np.sin(2 * np.pi * train['week_of_year'] / 26)
    train['cos_semi'] = np.cos(2 * np.pi * train['week_of_year'] / 26)

    # Add 2nd harmonic of semestral
    train['sin_semi_2'] = np.sin(4 * np.pi * train['week_of_year'] / 26)
    train['cos_semi_2'] = np.cos(4 * np.pi * train['week_of_year'] / 26)

    # Add quarterly Fourier terms
    train['sin_quarter'] = np.sin(2 * np.pi * train['week_of_year'] / 17)
    train['cos_quarter'] = np.cos(2 * np.pi * train['week_of_year'] / 17)

    # Add 2nd harmonic of quarterly
    train['sin_quarter_2'] = np.sin(4 * np.pi * train['week_of_year'] / 17)
    train['cos_quarter_2'] = np.cos(4 * np.pi * train['week_of_year'] / 17)

    # Add 'sport_event' feature: 1 if date between 01/05/2016 and 01/09/2016, else 0
    sport_event_start = pd.Timestamp('2016-05-01')
    sport_event_end = pd.Timestamp('2016-09-01')

    train['sport_event'] = ((train['day_id'] >= sport_event_start) & (train['day_id'] <= sport_event_end)).astype(int)

    #merge train and test
    merged_df = pd.concat([train, test], ignore_index=True)
    print(merged_df.tail(10))

    return merged_df, bu_feat