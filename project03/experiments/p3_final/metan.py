import numpy as np, pandas as pd, sys
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
y=pd.read_csv("/home/claude/ml-mini-project/project03/kc_house_data.csv")["price"].to_numpy().astype(float)
seed=int(sys.argv[1]); names=sys.argv[2:]; s=[]
for f,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=seed).split(y)):
    C=[np.load(f'/home/claude/p3f/nest/{n}_s{seed}_f{f}.npz') for n in names]
    m=LinearRegression(positive=True).fit(np.column_stack([c['oof'] for c in C]),y[tr])
    s.append(np.sqrt(((m.predict(np.column_stack([c['test'] for c in C]))-y[te])**2).mean()))
print(seed,names,'%.0f'%np.mean(s),np.round(s))
