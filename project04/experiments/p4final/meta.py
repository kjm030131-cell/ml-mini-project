import numpy as np, sys, os
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
exec(open('/home/claude/w4/feats.py').read())
def load(seed,name,f):
    d=np.load(f'/home/claude/w4/c{seed}/{name}_f{f}.npz'); o,t=d['oof'],d['test']
    if o.shape[1]==6: o,t=o[:,1:],t[:,1:]   # 확률은 한 열 빼서 공선성 제거
    return o,t
def score(seed,names,meta=lambda: LinearRegression(positive=True),post=None,ret=False):
    kf=KFold(10,shuffle=True,random_state=seed); rs=[]
    for f,(tr,te) in enumerate(kf.split(X)):
        L=[load(seed,n,f) for n in names]
        O=np.hstack([a for a,b in L]); T=np.hstack([b for a,b in L])
        m=meta().fit(O,y[tr]); p=m.predict(T)
        if post: p=post(p)
        rs.append(np.sqrt(np.mean((p-y[te])**2)))
    return (np.mean(rs),rs) if ret else np.mean(rs)
def avail(seed,n): return all(os.path.exists(f'/home/claude/w4/c{seed}/{n}_f{f}.npz') for f in range(10))
