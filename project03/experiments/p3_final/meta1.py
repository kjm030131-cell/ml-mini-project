# 화면용 메타 평가: 바깥 fold f 의 메타는 다른 fold 행의 OOF 로만 학습 (fold f 행 정답 미사용)
import numpy as np, pandas as pd, sys, glob, os, itertools
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
y=pd.read_csv("/home/claude/ml-mini-project/project03/kc_house_data.csv")["price"].to_numpy().astype(float)
for seed in [42,0]:
    names=sorted(os.path.basename(p)[:-len(f'_s{seed}.npy')] for p in glob.glob(f'/home/claude/p3f/oof/*_s{seed}.npy'))
    O={n:np.load(f'/home/claude/p3f/oof/{n}_s{seed}.npy') for n in names}
    folds=list(KFold(10,shuffle=True,random_state=seed).split(y))
    def sc(c):
        A=np.column_stack([O[n] for n in c]); s=[]
        for tr,te in folds:
            m=LinearRegression(positive=True).fit(A[tr],y[tr]); s.append(np.sqrt(((m.predict(A[te])-y[te])**2).mean()))
        return np.mean(s)
    print('seed',seed,{n:round(sc((n,))) for n in names})
    res=sorted((sc(c),c) for k in (2,3) for c in itertools.combinations(names,k) if 'lgb10' in c)
    for s,c in res[:12]: print('  %.0f'%s,c)
