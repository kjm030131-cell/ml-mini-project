import numpy as np, sys, itertools, glob, os
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression, LogisticRegression
proj=sys.argv[1]; exec(open(f'/home/claude/st/models_{proj}.py').read().split('MODELS=')[0])
kf=KFold(10,shuffle=True,random_state=42); folds=list(kf.split(np.arange(len(y))))
avail=[n for n in sorted({os.path.basename(p).rsplit('_f',1)[0] for p in glob.glob(f'cache_{proj}/*_f*.npz')}) if all(os.path.exists(f'cache_{proj}/{n}_f{f}.npz') for f in range(10))]
C={n:[np.load(f'cache_{proj}/{n}_f{f}.npz') for f in range(10)] for n in avail}
def score(names, metaC=1.0):
    s=[]
    for f,(tr,te) in enumerate(folds):
        A=np.hstack([C[n][f]['oof'] for n in names]); B=np.hstack([C[n][f]['test'] for n in names])
        if task=='reg':
            m=LinearRegression(positive=True).fit(A,y[tr]); s.append(np.sqrt(((m.predict(B)-y[te])**2).mean()))
        else:
            m=LogisticRegression(C=metaC,max_iter=5000).fit(A,y[tr]); s.append((m.predict(B)==y[te]).mean())
    return np.mean(s)
def single(n):
    s=[]
    for f,(tr,te) in enumerate(folds):
        T=C[n][f]['test']
        if task=='reg': s.append(np.sqrt(((T[:,0]-y[te])**2).mean()))
        else: s.append((T.argmax(1)==y[te]).mean())
    return np.mean(s)
print('단독:',{n:round(single(n),4) for n in avail})
res=[]
for k in range(1,min(6,len(avail))+1):
    for comb in itertools.combinations(avail,k): res.append((score(comb),comb))
res.sort(reverse=(task=='clf'))
for s,c in res[:12]: print(round(s,5),c)
