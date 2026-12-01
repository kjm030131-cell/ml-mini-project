import numpy as np, pandas as pd, json
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
task='reg'; KEEPDF={}
df=pd.read_csv("/home/claude/work/ML3/kc_house_data.csv")
nb=json.load(open('/home/claude/work/ML3/mini_proj_03_20221329.ipynb'))
exec(''.join(nb['cells'][1]['source']).split("housing_base")[0])
X=make_features(df); y=df["price"].to_numpy().astype(float)
lg=lambda **k: LGBMRegressor(subsample_freq=1,verbose=-1,n_jobs=1,**{**dict(n_estimators=1500,subsample=0.8,num_leaves=15,learning_rate=0.03,colsample_bytree=0.4),**k})
xg=lambda **k: XGBRegressor(n_jobs=1,**{**dict(n_estimators=3000,learning_rate=0.01,max_depth=6,subsample=0.8,colsample_bytree=0.6),**k})
log=lambda m: TransformedTargetRegressor(m,func=np.log,inverse_func=np.exp)
MODELS={
 "xgb": xg(), "xgb_log": log(xg()), "lgbm": lg(), "lgbm_log": log(lg()),
 "xgb_d7": xg(max_depth=7,colsample_bytree=0.5,min_child_weight=3),
 "xgb_d7_log": log(xg(max_depth=7,colsample_bytree=0.5,min_child_weight=3)),
 "lgbm_l63_log": log(lg(num_leaves=63,learning_rate=0.01,n_estimators=4000,min_child_samples=10)),
 "et_log": log(ExtraTreesRegressor(500,max_features=0.5,min_samples_leaf=1,random_state=42,n_jobs=1)),
 "gbr_log": log(GradientBoostingRegressor(n_estimators=1500,learning_rate=0.03,max_depth=5,subsample=0.8,random_state=42)),
}
MODELS.update({
 "lgbm_l127_log": log(lg(num_leaves=127,learning_rate=0.01,n_estimators=4000,min_child_samples=10)),
 "lgbm_l63_log_lr005": log(lg(num_leaves=63,learning_rate=0.005,n_estimators=8000,min_child_samples=10)),
 "lgbm_l63": lg(num_leaves=63,learning_rate=0.01,n_estimators=4000,min_child_samples=10),
 "lgbm_l63_log_mcs20_col3": log(lg(num_leaves=63,learning_rate=0.01,n_estimators=4000,min_child_samples=20,colsample_bytree=0.3)),
})
MODELS.update({
 "lgbm_best_log": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.25)),
 "lgbm_best_col15_log": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.15)),
})
