import numpy as np
import pandas as pd


class FeatureEngineer:
    def __init__(self, num_cols, cat_cols):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.num_medians = {}
        self.cat_fill_value = "None"

    def fit(self, X):
        # learn numerical medians (TRAIN ONLY)
        for col in self.num_cols:
            self.num_medians[col] = X[col].median()
        return self

    def transform(self, X):
        X = X.copy()

        # numerical missing values
        for col in self.num_cols:
            X[col] = X[col].fillna(self.num_medians[col])

        # categorical missing values
        for col in self.cat_cols:
            X[col] = X[col].fillna(self.cat_fill_value)

        # -------- Feature Creation --------
        X["TotalSF"] = (
            X.get("TotalBsmtSF", 0)
            + X.get("1stFlrSF", 0)
            + X.get("2ndFlrSF", 0)
        )

        X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
        X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]

        # skewness correction
        for col in self.num_cols:
            if X[col].skew() > 1:
                X[col] = np.log1p(X[col])

        return X
