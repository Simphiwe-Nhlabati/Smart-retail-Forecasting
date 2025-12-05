import pandas
import tempfile
import os
from src.load_data import load_data, clean_numeric_columns


def test_load_and_preprocess():
    df = pandas.DataFrame({
        'Date': ['2020-01-01', '2020-01-02'],
        'Units Sold': ['10', '20'],
        'Price': ['$1.00', '2.50']
    })
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
    try:
        df.to_csv(tmp.name, index=False)
        tmp.close()
        loaded = load_data(tmp.name)
        
        assert isinstance(loaded, pandas.DataFrame)
        pre = clean_numeric_columns(loaded)
        
        assert pandas.api.types.is_datetime64_any_dtype(pre['Date'])
        assert pre['Units Sold'].dtype.kind in 'ifu'
    
    finally:
        os.unlink(tmp.name)