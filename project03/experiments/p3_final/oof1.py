# 화면용(빠른) 10-fold OOF: 바깥 fold 마다 학습 9/10 → 시험 1/10 예측 저장
import sys,time,os; exec(open('/home/claude/p3f/common.py').read()); exec(open('/home/claude/p3f/models.py').read())
from sklearn.model_selection import KFold
name,seed=sys.argv[1],int(sys.argv[2]); p=f'/home/claude/p3f/oof/{name}_s{seed}.npy'
if os.path.exists(p) or name in open('/home/claude/p3f/skip').read().split(): sys.exit()
o=np.zeros(len(y)); t=time.time()
for tr,te in KFold(10,shuffle=True,random_state=seed).split(X):
    o[te]=clone(MODELS[name]).fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
os.makedirs('/home/claude/p3f/oof',exist_ok=True); np.save(p,o)
print(name,seed,'%.0fs'%(time.time()-t),'single %.0f'%np.mean([np.sqrt(((o[te]-y[te])**2).mean()) for _,te in KFold(10,shuffle=True,random_state=seed).split(X)]),flush=True)
