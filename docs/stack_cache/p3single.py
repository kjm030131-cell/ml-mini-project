import sys, time
exec(open('/home/claude/st/models_p3.py').read())
from sklearn.model_selection import KFold, cross_val_score
kf=KFold(10,shuffle=True,random_state=42)
cands={
 "l31_col0.15": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.15)),
 "l31_col0.2": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.2)),
 "l63_col0.2": log(lg(num_leaves=63,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.2)),
 "l31_col0.2_mcs3": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=3,colsample_bytree=0.2)),
 "l31_col0.6": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.6)),
 "l31_col0.25": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,colsample_bytree=0.25)),
 "l31_mcs5": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=5)),
 "l31_mcs20": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=20)),
 "l31_sub0.6": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,subsample=0.6)),
 "l31_lam5": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10,reg_lambda=5)),
 "lgbm_l63_log_lr005_n16000": log(lg(num_leaves=63,learning_rate=0.005,n_estimators=16000,min_child_samples=10)),
 "lgbm_l31_log_lr005_n12000": log(lg(num_leaves=31,learning_rate=0.005,n_estimators=12000,min_child_samples=10)),
 "xgb_lr005_n6000": xg(learning_rate=0.005,n_estimators=6000),
}
for n in sys.argv[1:]:
    t=time.time(); s=np.sqrt(-cross_val_score(cands[n],X,y,scoring="neg_mean_squared_error",cv=kf,n_jobs=2)).mean()
    line=f"| {n} | {s:.0f} | {time.time()-t:.0f}s |"; print(line,flush=True); open('p3single.md','a').write(line+'\n')
