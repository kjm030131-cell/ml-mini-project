import numpy as np, pandas as pd
df=pd.read_csv('/home/claude/ml-mini-project/project04/winequality-red.csv')
def make_features(df):
    X = df.drop(["quality"], axis=1).copy()
    X["so2_ratio"] = X["free sulfur dioxide"] / X["total sulfur dioxide"]
    X["alc_sulph"] = X["alcohol"] * X["sulphates"]
    X["alc_va"] = X["alcohol"] / X["volatile acidity"]
    X["log_sulph"] = np.log(X["sulphates"])
    X["log_chl"] = np.log(X["chlorides"])
    X["log_tso2"] = np.log(X["total sulfur dioxide"])
    X["acid_total"] = X["fixed acidity"] + X["volatile acidity"] + X["citric acid"]
    return X
X=make_features(df).values; y=df["quality"].to_numpy().astype(float)
