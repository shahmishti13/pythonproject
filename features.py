import numpy as np
import pandas as pd

def engineer(X):
    X = X.copy()
    X["SMOKE_GRP"] = pd.cut(X["CIGPDAY"], bins=[-1, 0, 10, 20, np.inf], labels=False)
    if "SEX" in X:
        X["FEMALE"] = (X["SEX"] == 2).astype(int)
        X["SMOKE_X_FEMALE"] = X["SMOKE_GRP"] * X["FEMALE"]
        X = X.drop(columns="SEX")
    if "GLUCOSE" in X:
        X["LOG_GLUCOSE"] = np.log(X["GLUCOSE"])
        X = X.drop(columns="GLUCOSE")
    return X
