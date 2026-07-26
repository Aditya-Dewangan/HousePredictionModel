import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

from src.preprocessing import load_data, split_data, get_column_types
from src.feature_engineering import FeatureEngineer
from src.feature_selection import FeatureSelector


def run_pipeline():
    # ---------- Load ----------
    df = load_data("data/train.csv")

    # ---------- Split ----------
    X_train, X_val, y_train, y_val = split_data(df, target="SalePrice")
    num_cols, cat_cols = get_column_types(X_train)

    # ---------- Feature Engineering ----------
    fe = FeatureEngineer(num_cols, cat_cols)
    fe.fit(X_train)

    X_train_fe = fe.transform(X_train)
    X_val_fe = fe.transform(X_val)

    # ---------- One-hot encoding ----------
    X_train_fe = pd.get_dummies(X_train_fe, drop_first=True)
    X_val_fe = X_val_fe.reindex(columns=X_train_fe.columns, fill_value=0)

    # ---------- Feature Selection ----------
    fs = FeatureSelector(k=40)
    fs.fit(X_train_fe, y_train)

    X_train_sel = fs.transform(X_train_fe)
    X_val_sel = fs.transform(X_val_fe)

    # ---------- Model ----------
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_train_sel, y_train)

    # ---------- Evaluation ----------
    preds = model.predict(X_val_sel)

    mse = mean_squared_error(y_val, preds)
    rmse = mse ** 0.5
    r2 = r2_score(y_val, preds)

    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.3f}")


if __name__ == "__main__":
    run_pipeline()
