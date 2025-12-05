import pandas
import os


def load_data(file_path: str) -> pandas.DataFrame:
    """Load data from a CSV file into a pandas DataFrame.

    Args:
        file_path (str): The path to the CSV file.
    Returns:
        pandas.DataFrame: The loaded data.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    data = pandas.read_csv(file_path)
    return data


def summarize_df(df: pandas.DataFrame) -> pandas.DataFrame:
    """
    Summarizes a DataFrame by providing basic statistics for each column.

    Parameters:
    df (pandas.DataFrame): The input DataFrame to summarize.

    Returns:
    pandas.DataFrame: A DataFrame containing summary statistics for each column.
    """
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "null_counts": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.to_dict(),
        "describe": df.describe().to_dict(),
    }
    

def clean_numeric_columns(df: pandas.DataFrame, columns: list) -> pandas.DataFrame:
    """
    Cleans specified columns in a DataFrame by removing non-numeric characters
    and converting them to numeric types.

    Args:
        df (pandas.DataFrame): The input DataFrame.
        columns (list): A list of column names to clean.

    Returns:
        pandas.DataFrame: The cleaned DataFrame.
    """
    clean_cols = df[columns].astype(str).apply(lambda col: col.str.strip())
    
    clean_cols = clean_cols.apply(lambda col: col.str.replace(r'\(([^)]+)\)', r'-\1', regex=True))
    clean_cols = clean_cols.apply(lambda col: col.str.replace(r'[^0-9\.\-eE]', '', regex=True))
    
    return clean_cols.apply(pandas.to_numeric, errors='coerce')