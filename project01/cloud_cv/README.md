# 1번 10-fold 점수 클라우드 병렬 확인

- 목적: 제출 노트북(`project01/mini_proj_01_20221329.ipynb`)과 **같은 코드·같은 fold(KFold 10, shuffle=True, random_state=42)·같은 하이퍼파라미터**로 실제 10-fold 정확도를 미리 확인
- `grid.json`: 노트북 2번 셀과 같은 20,000개 Grid Search 결과 (C=30, gamma=0.015)
- 클라우드 세션 5개가 fold 2개씩 `python3 cv_fold.py a b` 로 계산 → `results/fold_<k>.md` 를 `cloud-cv/f<a><b>` 브랜치에 올림
- **제출용 노트북 출력은 맥에서 노트북을 처음부터 끝까지 한 번 실행해서 만든다** (여기 결과는 점수 확인용)
