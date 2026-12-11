import numpy as np
from sklearn.ensemble import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.svm import SVR, SVC
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
def lrp(): return make_pipeline(StandardScaler(), LinearRegression())
MODELS={
 "ada": AdaBoostRegressor(ExtraTreesRegressor(n_estimators=200, max_features=0.25, random_state=42), n_estimators=60, learning_rate=0.3, random_state=42),
 "lr": lrp(),
 "etc": ExtraTreesClassifier(1000, max_features=0.25, random_state=42, n_jobs=1),
 "rfc": RandomForestClassifier(1000, max_features=0.33, random_state=42, n_jobs=1),
 "gbr_lrinit": GradientBoostingRegressor(init=lrp(), n_estimators=600, learning_rate=0.02, max_depth=5, subsample=0.8, random_state=42),
 "lgbm_lin": LGBMRegressor(linear_tree=True, n_estimators=1000, learning_rate=0.01, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, linear_lambda=1.0, verbose=-1, n_jobs=1),
 "svr_qt": make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution='normal'), SVR(C=1, gamma=0.03, epsilon=0.3)),
 "et_leaf5": ExtraTreesRegressor(1000, max_features=0.5, min_samples_leaf=5, random_state=42, n_jobs=1),
 "lgbm_huber": LGBMRegressor(objective='huber', alpha=0.9, n_estimators=2000, learning_rate=0.01, num_leaves=31, min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=1),
 "logit": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
}
CLF={"etc","rfc","logit"}
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import SGDRegressor
RAW=list(range(11))
MODELS["ada_raw"]=make_pipeline(ColumnTransformer([("raw","passthrough",RAW)]), AdaBoostRegressor(ExtraTreesRegressor(n_estimators=200, max_features=0.25, random_state=42), n_estimators=60, learning_rate=0.3, random_state=42))
MODELS["lr_raw"]=make_pipeline(ColumnTransformer([("raw","passthrough",RAW)]), StandardScaler(), LinearRegression())
MODELS["lr_sq"]=make_pipeline(FunctionTransformer(lambda A: np.c_[A, A**2]), StandardScaler(), LinearRegression())
MODELS["lr_log"]=make_pipeline(FunctionTransformer(lambda A: np.c_[A, np.log1p(np.abs(A))]), StandardScaler(), LinearRegression())
MODELS["sgd_huber"]=make_pipeline(StandardScaler(), SGDRegressor(loss='huber', epsilon=0.5, alpha=1e-4, max_iter=5000, random_state=42))
