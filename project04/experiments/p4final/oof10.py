import numpy as np, os, sys, time
from sklearn.model_selection import KFold
from sklearn.base import clone
exec(open('/home/claude/w4/feats.py').read()); exec(open('/home/claude/w4/models.py').read())
seed=int(sys.argv[1])
for name in sys.argv[2:]:
    m=MODELS[name]; clf=name in CLF
    yy = y.astype(int) if clf else y
    kf=KFold(10,shuffle=True,random_state=seed); kf5=KFold(10,shuffle=True,random_state=42)
    os.makedirs(f'/home/claude/w4/i10c{seed}',exist_ok=True)
    out=lambda e,A: e.predict_proba(A) if clf else e.predict(A)[:,None]
    for f,(tr,te) in enumerate(kf.split(X)):
        p=f'/home/claude/w4/i10c{seed}/{name}_f{f}.npz'
        if os.path.exists(p): continue
        t=time.time(); oof=None
        for itr,ite in kf5.split(tr):
            e=clone(m).fit(X[tr[itr]],yy[tr[itr]]); o=out(e,X[tr[ite]])
            if clf and o.shape[1]!=6:  # 누락 클래스 보정
                full=np.zeros((len(ite),6)); full[:,(e.classes_-3)]=o; o=full
            if oof is None: oof=np.zeros((len(tr),o.shape[1]))
            oof[ite]=o
        e=clone(m).fit(X[tr],yy[tr]); tp=out(e,X[te])
        if clf and tp.shape[1]!=6:
            full=np.zeros((len(te),6)); full[:,(e.classes_-3)]=tp; tp=full
        np.savez(p,oof=oof,test=tp); print(seed,name,f,'%.0fs'%(time.time()-t),flush=True)
