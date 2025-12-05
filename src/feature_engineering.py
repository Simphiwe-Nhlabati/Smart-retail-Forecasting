def create_time_features(series_df):
    """
    Creates time-based features from a daily time series DataFrame.

    Args:
        series_df (pandas.DataFrame): The input daily time series DataFrame.

    Returns:
        pandas.DataFrame: The DataFrame with additional time-based features.
    """
    data_info = series_df.copy()
    data_info['dayofweek'] = data_info['ds'].dt.dayofweek
    data_info['month'] = data_info['ds'].dt.month
    data_info['day'] = data_info['ds'].dt.day
    data_info['is_weekend'] = data_info['dayofweek'].isin([5, 6]).astype(int)
    
    for lag in (1, 7, 14):
        data_info[f'lag_{lag}'] = data_info['y'].shift(lag)
    
    data_info['roll_7'] = data_info['y'].shift(1).rolling(7, min_periods=1).mean()
    
    return data_info.dropna().reset_index(drop=True)