from src.training import train_random_forest
from src.models.evalute import evaluate
import numpy


def test_train_predict_evaluate():
    X = numpy.DataFrame({'f1': numpy.arange(100), 'f2': numpy.arange(100) * 2})
    y = X['f1'] * 0.5 + X['f2'] * 0.1
    
    X_train, X_test = X.iloc[:80], X.iloc[80:]
    y_train, y_test = y.iloc[:80], y.iloc[80:]
    
    model = train_random_forest(X_train, y_train, n_estimators=5)
    preds = predict_model(model, X_test)
    metrics = evaluate(y_test.values, preds)
    
    assert 'RMSE' in metrics and 'MAPE' in metrics
    assert metrics['RMSE'] >= 0