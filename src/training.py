import mlflow
from typing import Any, Dict
import numpy
import pandas
import optuna
from sklearn.ensemble import RandomForestRegressor
from optuna.pruners import MedianPruner
from sklearn.metrics import (
                            mean_squared_error, 
                            mean_absolute_error, 
                            mean_absolute_percentage_error
                            )


def prepare_daily_series(df: pandas.DataFrame, date_col='Date', target_col='Units Sold'):
    """
    Prepares a daily time series DataFrame for forecasting.

    Args:
        df (pandas.DataFrame): The input DataFrame.
        date_col (str): The name of the date column.
        target_col (str): The name of the target column.

    Returns:
        pandas.DataFrame: The prepared daily time series DataFrame.
    """
    df[date_col] = pandas.to_datetime(df[date_col])
    daily_df = df.groupby(date_col)[target_col].sum().reset_index().rename(columns={date_col: 'ds', target_col: 'y'})
    
    return daily_df


def set_experiment(experiment_name: str):
    """Sets the MLflow experiment. If the experiment does not exist, it creates a new one.

    Args:
        experiment_name (str): The name of the MLflow experiment to set or create.
    """
    mlflow.set_experiment(experiment_name)
    
    
def start_run(run_name: str, nested: bool = False):
    """Context manager to start an MLflow run."""
    return mlflow.start_run(run_name=run_name, nested=nested)


def log_params(params: Dict[str, Any]) -> None:
    """Log parameters to MLflow."""
    mlflow.log_params(params)


def log_metrics(metrics: Dict[str, float]) -> None:
    """Log metrics to MLflow."""
    for key, value in metrics.items():
        mlflow.log_metric(key, value)


def log_model(model, artifact_path: str) -> None:
    """Log sklearn model to MLflow."""
    mlflow.sklearn.log_model(model, artifact_path)
    

def end_run() -> None:
    """End the current MLflow run."""
    mlflow.end_run()
    
    
def train_random_forest(X_train, y_train, **kwargs):
    """ Trains a Random Forest Regressor on the provided training data.
    Args:
        X_train (pandas.DataFrame): The training feature set.
        y_train (pandas.Series): The training target variable.
            Returns:
            
        RandomForestRegressor: The trained Random Forest model.
    
    **kwargs: Additional keyword arguments to pass to the RandomForestRegressor constructor.
    
    Returns:
        RandomForestRegressor: The trained Random Forest model.
    """
    model_rf = RandomForestRegressor(n_jobs=-1, random_state=42, **kwargs)
    model_rf.fit(X_train, y_train)
    
    return model_rf


def objective_random_forest(trial, X_train, y_train, X_test, y_test):
    """Optuna objective function for Random Forest hyperparameter tuning."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 5, 50),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2'])
    }
    
    with start_run(nested=True):
        log_params(params)
        
        model = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        rmse = numpy.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        mape = mean_absolute_percentage_error(y_test, preds)
        
        metrics = {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}
        log_metrics(metrics)
    
    return rmse


def tune_random_forest(X_train, y_train, X_test, y_test, n_trials: int = 20, experiment_name: str = "Retail_Forecasting"):
    """Run Optuna study for Random Forest tuning with MLflow tracking."""
    set_experiment(experiment_name)
    
    with start_run(run_name="RandomForest_Optuna_Tuning"):
        study = optuna.create_study(direction='minimize', pruner=MedianPruner())
        
        # Create objective with bound parameters
        objective_function = lambda trial: objective_random_forest(trial, X_train, y_train, X_test, y_test)
        study.optimize(objective_function, 
                       n_trials=n_trials, 
                       show_progress_bar=True)
        
        best_trial = study.best_trial
        best_params = best_trial.params
        
        # Train final model with best parameters
        final_model = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
        final_model.fit(X_train, y_train)
        
        preds_final = final_model.predict(X_test)
        rmse_final = numpy.sqrt(mean_squared_error(y_test, preds_final))
        mae_final = mean_absolute_error(y_test, preds_final)
        mape_final = mean_absolute_percentage_error(y_test, preds_final)
        
        log_params(best_params)
        final_metrics = {'Final_RMSE': rmse_final, 'Final_MAE': mae_final, 'Final_MAPE': mape_final}
        log_metrics(final_metrics)
        log_model(final_model, "best_random_forest_model")
        
        result = {
            'model': final_model,
            'best_params': best_params,
            'best_trial_value': best_trial.value,
            'metrics': final_metrics
        }
        return result