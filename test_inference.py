import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.preprocessing import load_data, get_column_types
from src.feature_engineering import FeatureEngineer
from src.feature_selection import FeatureSelector


def generate_submission():
    # ---------- Load full training data ----------
    train_df = load_data("data/train.csv")

    X = train_df.drop(columns=["SalePrice"])
    y = train_df["SalePrice"]

    num_cols, cat_cols = get_column_types(X)

    # ---------- Feature Engineering ----------
    fe = FeatureEngineer(num_cols, cat_cols)
    fe.fit(X)
    X_fe = fe.transform(X)

    X_fe = pd.get_dummies(X_fe, drop_first=True)

    # ---------- Feature Selection ----------
    fs = FeatureSelector(k=40)
    fs.fit(X_fe, y)
    X_sel = fs.transform(X_fe)

    # ---------- Train final model ----------
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_sel, y)

    # ---------- Load Kaggle test data ----------
    test_df = load_data("data/test.csv")
    test_ids = test_df["Id"]

    X_test_fe = fe.transform(test_df)
    X_test_fe = pd.get_dummies(X_test_fe, drop_first=True)
    X_test_fe = X_test_fe.reindex(columns=X_fe.columns, fill_value=0)

    X_test_sel = fs.transform(X_test_fe)

    # ---------- Predict ----------
    preds = model.predict(X_test_sel)

    # ---------- Create submission ----------
    submission = pd.DataFrame({
        "Id": test_ids,
        "SalePrice": preds
    })

    submission.to_csv("submission.csv", index=False)
    print("submission.csv generated successfully")


if __name__ == "__main__":
    generate_submission()
