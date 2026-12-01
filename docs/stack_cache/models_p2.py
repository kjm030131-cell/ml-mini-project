import numpy as np, pandas as pd
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
task='clf'; KEEPDF={}
df=pd.read_csv("/home/claude/work/ML2/train.csv")
y=OrdinalEncoder().fit_transform(df[["Activity"]]).ravel().astype(int)
X=df.drop(["subject","Activity"],axis=1)
MODELS={
 "svc": SVC(C=30,gamma=0.02),
 "lgbm": LGBMClassifier(n_estimators=1500,learning_rate=0.05,colsample_bytree=0.3,verbose=-1,n_jobs=1),
 "lgbm_l63": LGBMClassifier(n_estimators=1500,learning_rate=0.05,num_leaves=63,colsample_bytree=0.2,verbose=-1,n_jobs=1),
 "lr": LogisticRegression(C=100,max_iter=5000),
 "linsvc": LinearSVC(C=1,max_iter=20000),
 "et": ExtraTreesClassifier(500,random_state=42,n_jobs=1),
 "xgb": XGBClassifier(n_estimators=600,learning_rate=0.1,max_depth=6,colsample_bytree=0.3,n_jobs=1),
}
