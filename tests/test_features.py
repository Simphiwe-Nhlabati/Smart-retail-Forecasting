from src.feature_engineering import create_time_features
fr
import pandas


def test_create_daily_sales_and_splits():
    dates = pandas.date_range('2020-01-01', periods=30, freq='D')
    df = pandas.DataFrame({'Date': dates, 'Units Sold': list(range(1, 31))})
    daily = create_daily_sales(df)
    
    assert 'lag_1' in daily.columns and 'roll_7' in daily.columns
    X_train, X_test, y_train, y_test = make_train_test(daily, horizon_days=7)
    
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0