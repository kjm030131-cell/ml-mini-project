# 1번 아이디어 시험: 학습 15만 / 검증 4만 (훈련셋 안에서만 나눔), 특성은 이미지 한 장만 보고 계산 (HOG·증강·PCA 없음)
# 사용: python3 holdout.py --split 11 --gamma 6 --C 30 --stroke 1.5 --prof 1.0 --deskew 1.0 --tag 이름
import json, os, sys, time, argparse
import numpy as np
ap = argparse.ArgumentParser()
for k, v in dict(split=11, gamma=6.0, C=30.0, stroke=1.5, prof=1.0, deskew=1.0).items():
    ap.add_argument('--' + k, type=type(v), default=v)
ap.add_argument('--tag', default='exp')
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
nb = json.load(open(os.path.join(ROOT, 'project01', 'mini_proj_01_20221329.ipynb')))
src = ''.join(nb['cells'][3]['source'])
assert 'alpha = cov / (vy + 1e-6)' in src
DF = a.deskew
exec(src.replace('alpha = cov / (vy + 1e-6)', 'alpha = DF * cov / (vy + 1e-6)'))
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
d = np.vstack([np.load(os.path.join(ROOT, 'data', f'emnist_digits_train_part{i}.npz'))['d'] for i in range(4)])
idx = np.random.RandomState(a.split).permutation(len(d))[:190000]
X = d[idx, 1:].astype(np.float32); y = d[idx, 0]; del d
F = []
for s in range(0, len(X), 10000):
    Xc = X[s:s + 10000] / 255.0
    dk = deskew(np.ascontiguousarray(Xc.reshape(-1, 28, 28).transpose(0, 2, 1)))
    F.append(normalize(np.hstack([dk.reshape(len(dk), -1), stroke_features(dk) * a.stroke, profiles(dk) * a.prof]).astype(np.float64)))
F = np.vstack(F); del X
t = time.time()
p = SVC(C=a.C, gamma=a.gamma, cache_size=1500).fit(F[:150000], y[:150000]).predict(F[150000:])
err = int((p != y[150000:]).sum())
line = f'| {a.tag} | 분할{a.split} | C={a.C} gamma={a.gamma} 획={a.stroke} 윤곽={a.prof} 보정강도={a.deskew} | 오답 {err} / 40000 | {1-err/40000:.5f} | {time.time()-t:.0f}s |'
print(line, flush=True)
os.makedirs(os.path.join(HERE, 'holdout_results'), exist_ok=True)
open(os.path.join(HERE, 'holdout_results', f'{a.tag}.md'), 'w').write(line + '\n')
