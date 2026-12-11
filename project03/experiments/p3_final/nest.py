# 누수 없는 스태킹 재료: 바깥 KFold(10,shuffle,seed) fold 마다 내부 KFold(5,shuffle,42) OOF + 전체학습 시험예측
import sys,time,os; exec(open('/home/claude/p3f/common.py').read()); exec(open('/home/claude/p3f/models.py').read())
from sklearn.model_selection import KFold
name,seed,f0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else -1
kf5=KFold(5,shuffle=True,random_state=42); os.makedirs('/home/claude/p3f/nest',exist_ok=True)
for f,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=seed).split(X)):
    if f0>=0 and f%2!=f0: continue
    p=f'/home/claude/p3f/nest/{name}_s{seed}_f{f}.npz'
    if os.path.exists(p): continue
    t=time.time(); oof=np.zeros(len(tr))
    for a,b in kf5.split(tr):
        oof[b]=clone(MODELS[name]).fit(X.iloc[tr[a]],y[tr[a]]).predict(X.iloc[tr[b]])
    tp=clone(MODELS[name]).fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
    np.savez(p,oof=oof,test=tp); print(name,seed,f,'%.0fs'%(time.time()-t),flush=True)
