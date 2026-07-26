import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path):
    """
    Load dataset from given path
    """
    df = pd.read_csv(path)
    return df


def split_data(df, target, test_size=0.2, random_state=42):
    """
    Split data into train and validation sets
    """
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_val, y_train, y_val

def get_column_types(X):
    """
    Identify numerical and categorical columns
    """
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    # Remove ID column if present
    if "Id" in num_cols:
        num_cols.remove("Id")

    return num_cols, cat_cols


if __name__ == "__main__":
    df = load_data("data/train.csv")
    print("Dataset shape:", df.shape)

    X_train, X_val, y_train, y_val = split_data(df, target="SalePrice")
    num_cols, cat_cols = get_column_types(X_train)
    print("Train shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print(f"Numerical columns: {len(num_cols)}")
    print(f"Categorical columns: {len(cat_cols)}")