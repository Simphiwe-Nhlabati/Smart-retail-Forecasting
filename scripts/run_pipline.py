import os
import numpy
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error,
                             mean_absolute_error,
                             mean_absolute_percentage_error
                             )

# sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.load_data import load_data, clean_numeric_columns
from src.training import (tune_random_forest,
                          prepare_daily_series,
                          train_random_forest
                          )


def run_pipeline(args):
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    mlruns_path = args.mlflow_url or os.path.join(project_root, 'mlruns')
    mlflow.set_tracking_uri(mlruns_path)
    mlflow.set_experiment(args.experiment)
    
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_param('model', 'RandomForestRegressor')
        mlflow.log_param('model_type', args.model_type)
        mlflow.log_param('optuna_trials', args.optuna_trials)
        
        print("Loading data...")
        df = load_data(args.input)
        print(f"Data loaded with the following shape:, {df.shape[0]} and following columns: {df.shape[1]}")
        
        print("Cleaning numeric columns...")
        df = clean_numeric_columns(df)
        
        cleaned_path = os.path.join(project_root, 'data', 'processed', 'smart_retail_forecasting_cleaned.csv')
        os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
        df.to_csv(cleaned_path, index=False)
        print(f"Cleaned data saved to {cleaned_path} | shape: {df.shape}")
        
        print("Preparing daily series...")
        daily_df = prepare_daily_series(df)
        
        # df[cols] = pandas.to_datetime(df[cols])
        # daily_df = df.groupby(date_col)[target_col].sum().reset_index().rename(columns={date_col: 'ds', target_col: 'y'})
        
        print(f"Daily series prepared with shape: {daily_df.shape}")
        
        print("Training model using train/test split...")
        target_col = 'y'
        feature_cols = [c for c in daily_df.columns if c not in ['ds', target_col]]

        X = daily_df[feature_cols]
        y = daily_df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=42, shuffle=False  # or True, depending on time-series handling
        )
        
        print("Training model with MLflow tracking...")
        model_params = {}  # or use args to pass n_estimators, etc.

        model, metrics = train_random_forest(
            model_type=args.model_type,  # e.g. 'RandomForest' or 'LightGBM'
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_params=model_params,
            run_name=f"{args.model_type}_Training"
        )

        # Optionally log summary metrics to the outer pipeline run
        mlflow.log_metrics({
            'pipeline_RMSE': metrics['RMSE'],
            'pipeline_MAE': metrics['MAE'],
            'pipeline_MAPE': metrics['MAPE'],
        })
        
        print("Running Optuna hyperparameter optimization for RandomForestRegressor...")

        tuning_result = tune_random_forest(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            n_trials=args.optuna_trials,
            experiment_name=args.experiment,
        )

        best_model = tuning_result["model"]
        best_params = tuning_result["best_params"]
        best_metrics = tuning_result["metrics"]

        print("Best hyperparameters found by Optuna:")
        print(best_params)
        print("Best validation metrics:")
        print(best_metrics)

        # Log best params/metrics into the outer pipeline run
        mlflow.log_params({f"rf_optuna_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({
            "rf_optuna_Final_RMSE": best_metrics.get("Final_RMSE", numpy.nan),
            "rf_optuna_Final_MAE": best_metrics.get("Final_MAE", numpy.nan),
            "rf_optuna_Final_MAPE": best_metrics.get("Final_MAPE", numpy.nan),
        })

        print("Evaluating optimized RandomForestRegressor on held-out test set...")
        test_preds = best_model.predict(X_test)
        test_rmse = numpy.sqrt(mean_squared_error(y_test, test_preds))
        test_mae = mean_absolute_error(y_test, test_preds)
        test_mape = mean_absolute_percentage_error(y_test, test_preds)

        mlflow.log_metrics({
            "rf_test_RMSE": test_rmse,
            "rf_test_MAE": test_mae,
            "rf_test_MAPE": test_mape,
        })

        print("Optimized model test metrics:")
        print({
            "rf_test_RMSE": test_rmse,
            "rf_test_MAE": test_mae,
            "rf_test_MAPE": test_mape,
        })

        print("Training with optimized hyperparameters completed.")
        
        print("Training completed.")
        
        
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run retail forecasting pipeline with MLflow tracking")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--experiment", type=str, default="Retail_Forecasting", help="MLflow experiment name")
    parser.add_argument("--run_name", type=str, default="full_pipeline_run", help="MLflow run name")
    parser.add_argument("--mlflow_url", type=str, default=None, help="MLflow tracking URI or local mlruns path")
    parser.add_argument("--model_type", type=str, default="RandomForest", choices=["RandomForest", "LightGBM"])
    parser.add_argument("--optuna_trials", type=int, default=20, help="Number of Optuna trials (if used)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test size fraction for train/test split")

    args = parser.parse_args()
    run_pipeline(args)