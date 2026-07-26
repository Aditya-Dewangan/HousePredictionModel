import pandas as pd
from sklearn.feature_selection import mutual_info_regression


class FeatureSelector:
    def __init__(self, k=40):
        self.k = k
        self.selected_features = None

    def fit(self, X, y):
        mi = mutual_info_regression(X, y, random_state=42)
        mi_series = pd.Series(mi, index=X.columns)
        self.selected_features = (
            mi_series.sort_values(ascending=False)
            .head(self.k)
            .index
            .tolist()
        )
        return self

    def transform(self, X):
        return X[self.selected_features]
