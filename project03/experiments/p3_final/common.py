import numpy as np, pandas as pd, json
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
df=pd.read_csv("/home/claude/ml-mini-project/project03/kc_house_data.csv")
nb=json.load(open('/home/claude/ml-mini-project/project03/mini_proj_03_20221329_next.ipynb'))
exec(''.join(nb['cells'][1]['source']).split("housing_base")[0])
X=make_features(df); y=df["price"].to_numpy().astype(float)
class PPS(RegressorMixin, BaseEstimator):
    def __init__(self, model=None, col="sqft_living"):
        self.model=model; self.col=col
    def fit(self, X, y):
        self.model_=clone(self.model).fit(X, np.log(y/X[self.col].values)); return self
    def predict(self, X):
        return np.exp(self.model_.predict(X))*X[self.col].values
log=lambda m: TransformedTargetRegressor(m,func=np.log,inverse_func=np.exp)
lg=lambda **k: LGBMRegressor(subsample_freq=1,verbose=-1,n_jobs=1,**{**dict(n_estimators=12000,learning_rate=0.005,num_leaves=31,min_child_samples=10,subsample=0.8,colsample_bytree=0.10),**k})
xg=lambda **k: XGBRegressor(n_jobs=1,**{**dict(n_estimators=3000,learning_rate=0.01,max_depth=6,subsample=0.8,colsample_bytree=0.6),**k})
