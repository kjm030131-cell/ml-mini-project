# 1번 제출 노트북(project01/mini_proj_01_20221329.ipynb)과 똑같은 코드로 10-fold 중 일부 fold 만 계산한다.
# 사용: python3 cv_fold.py grid            -> 20,000개 Grid Search (노트북 2번 셀과 동일) 결과를 grid.json 에 저장
#       python3 cv_fold.py 0 1             -> fold 0, 1 을 계산해 results/fold_<k>.npz 와 results/fold_<k>.md 에 저장
import json, sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
nb = json.load(open(os.path.join(ROOT, 'project01', 'mini_proj_01_20221329.ipynb')))
src = [''.join(c['source']) for c in nb['cells']]
# 노트북 0~2번 셀(csv 읽기) 대신 저장소의 npz(같은 csv 를 같은 순서로 저장, 검증 완료)를 읽는다
data_train = np.vstack([np.load(os.path.join(ROOT, 'data', f'emnist_digits_train_part{i}.npz'))['d'] for i in range(4)])
X_train = data_train[:, 1:].astype(np.float32); y_train = data_train[:, 0].copy(); del data_train
exec(src[3])                       # 특성 함수들 (HOG 없음)
exec(src[4].replace('X_fe.shape', ''))   # X_fe = make_features(X_train)
head = src[5].split('models = {')[0]     # KFold, kf, kf3, sub, Xs 정의 (모델 비교 루프는 생략)
exec(head)
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
if sys.argv[1] == 'grid':
    exec(src[6])
    json.dump(grid_search.best_params_, open(os.path.join(HERE, 'grid.json'), 'w'))
    sys.exit()
best = json.load(open(os.path.join(HERE, 'grid.json')))
del Xs_raw, Xs
from sklearn.svm import SVC
folds = list(kf.split(X_fe))
for k in map(int, sys.argv[1:]):
    out = os.path.join(HERE, 'results', f'fold_{k}.npz')
    if os.path.exists(out): continue
    tr, te = folds[k]; t = time.time()
    clf = SVC(cache_size=1000, **best).fit(X_fe[tr], y_train[tr])
    pred = clf.predict(X_fe[te]); acc = (pred == y_train[te]).mean()
    np.savez(out, te=te, pred=pred)
    open(os.path.join(HERE, 'results', f'fold_{k}.md'), 'w').write(f'| fold {k} | {acc:.6f} | {len(te)} | {(time.time()-t)/60:.0f}분 | {best} |\n')
    print(f'fold {k} acc {acc:.6f} {(time.time()-t)/60:.0f}분', flush=True)
