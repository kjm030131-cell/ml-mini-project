# 누수 없는 스태킹 재료 캐시: 바깥 KFold(10, shuffle) 각 fold 마다
#  - 학습 부분 안에서 KFold(5, shuffle) 로 만든 out-of-fold 예측 (메타 학습용)
#  - 학습 부분 전체로 다시 학습한 뒤 시험 부분 예측 (메타 시험용)
import numpy as np, pandas as pd, json, sys, os, time
from sklearn.model_selection import KFold
from sklearn.base import clone
proj, name = sys.argv[1], sys.argv[2]
exec(open(f'/home/claude/st/models_{proj}.py').read())   # X, y, MODELS, task
m = MODELS[name]
kf = KFold(10, shuffle=True, random_state=42); kf5 = KFold(5, shuffle=True, random_state=42)
os.makedirs(f'cache_{proj}', exist_ok=True)
def out(est, Xa):
    if task == 'clf':
        return est.decision_function(Xa) if hasattr(est, 'decision_function') and not hasattr(est, 'predict_proba') else est.predict_proba(Xa)
    return est.predict(Xa)[:, None]
Xv = X.values if hasattr(X, 'values') and not KEEPDF.get(name) else X
for f, (tr, te) in enumerate(kf.split(X)):
    p = f'cache_{proj}/{name}_f{f}.npz'
    if os.path.exists(p): continue
    t = time.time()
    take = (lambda idx: X.iloc[idx]) if KEEPDF.get(name) else (lambda idx: Xv[idx])
    Xtr, ytr = take(tr), y[tr]
    oof = None
    for itr, ite in kf5.split(tr):
        e = clone(m).fit(take(tr[itr]), ytr[itr]); o = out(e, take(tr[ite]))
        if oof is None: oof = np.zeros((len(tr), o.shape[1]))
        oof[ite] = o
    e = clone(m).fit(Xtr, ytr); tp = out(e, take(te))
    np.savez(p, oof=oof, test=tp)
    print(name, 'fold', f, '%.0fs' % (time.time() - t), flush=True)
