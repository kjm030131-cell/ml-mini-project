import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
task='reg'; KEEPDF={}
df=pd.read_csv('/home/claude/work/ML4/winequality-red.csv')
X = df.drop(["quality"], axis=1).copy()
X["so2_ratio"] = X["free sulfur dioxide"] / X["total sulfur dioxide"]
X["alc_sulph"] = X["alcohol"] * X["sulphates"]
X["alc_va"] = X["alcohol"] / X["volatile acidity"]
X["log_sulph"] = np.log(X["sulphates"])
X["log_chl"] = np.log(X["chlorides"])
X["log_tso2"] = np.log(X["total sulfur dioxide"])
X["acid_total"] = X["fixed acidity"] + X["volatile acidity"] + X["citric acid"]
y=df["quality"].to_numpy().astype(float)
MODELS={
 "et": ExtraTreesRegressor(1000,max_features=0.25,random_state=42,n_jobs=1),
 "et_mf5": ExtraTreesRegressor(1000,max_features=0.5,random_state=42,n_jobs=1),
 "xgb": XGBRegressor(n_estimators=1500,learning_rate=0.01,max_depth=8,subsample=0.8,colsample_bytree=0.5,n_jobs=1),
 "rf": RandomForestRegressor(1000,max_features=0.33,random_state=42,n_jobs=1),
 "svr": make_pipeline(StandardScaler(),SVR(C=1,gamma=0.03,epsilon=0.3)),
 "svr_hi": make_pipeline(StandardScaler(),SVR(C=10,gamma=0.1,epsilon=0.1)),
 "lgbm": LGBMRegressor(n_estimators=2000,learning_rate=0.01,num_leaves=63,min_child_samples=1,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,verbose=-1,n_jobs=1),
 "gbr": GradientBoostingRegressor(n_estimators=800,learning_rate=0.02,max_depth=6,subsample=0.8,random_state=42),
 "bag_dt": BaggingRegressor(DecisionTreeRegressor(),n_estimators=500,random_state=42,n_jobs=1),
 "lr": make_pipeline(StandardScaler(),LinearRegression()),
}
