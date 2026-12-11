class PPA(RegressorMixin, BaseEstimator):
    # log(price) - a*log(col) 학습 (a=1 이면 평당가격), 같은 행만 사용
    def __init__(self, model=None, col="sqft_living", a=1.0):
        self.model=model; self.col=col; self.a=a
    def fit(self, X, y):
        self.model_=clone(self.model).fit(X, np.log(y)-self.a*np.log(X[self.col].values)); return self
    def predict(self, X):
        return np.exp(self.model_.predict(X)+self.a*np.log(X[self.col].values))
MODELS={
 "lgb10": log(lg()),
 "pxgb": PPS(xg()),
 "pxgb_d7": PPS(xg(max_depth=7,colsample_bytree=0.5)),
 "pxgb_d8": PPS(xg(max_depth=8,colsample_bytree=0.5,min_child_weight=3)),
 "pxgb_c4": PPS(xg(colsample_bytree=0.4)),
 "pxgb_l15": PPS(xg(),col="sqft_living15"),
 "pxgb_ab": PPS(xg(),col="sqft_above"),
 "pxgb_a05": PPA(xg(),a=0.5),
 "plgb10": PPS(lg()),
}
class PRaw(RegressorMixin, BaseEstimator):
    # 가격/면적 을 log 없이 학습, w 제곱근 가중(면적^w) — 같은 행만 사용
    def __init__(self, model=None, col="sqft_living", w=0.0):
        self.model=model; self.col=col; self.w=w
    def fit(self, X, y):
        s=X[self.col].values; self.model_=clone(self.model).fit(X, y/s, sample_weight=s**self.w); return self
    def predict(self, X):
        return self.model_.predict(X)*X[self.col].values
MODELS.update({
 "pxgb_lot": PPS(xg(),col="sqft_lot"),
 "pxgb_raw": PRaw(xg()),
 "pxgb_rw1": PRaw(xg(),w=1.0),
 "pxgb_rw2": PRaw(xg(),w=2.0),
})
MODELS.update({
 "pxgb_lr005": PPS(xg(learning_rate=0.005,n_estimators=6000)),
 "pxgb_s1": PPS(xg(random_state=1)),
})
