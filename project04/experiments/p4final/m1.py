exec(open('/home/claude/w4/meta.py').read())
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
for s in (42,0):
    print(s,'clip',score(s,['ada','lr'],post=lambda p: np.clip(p,3,8)))
    print(s,'poly2 meta',score(s,['ada','lr'],meta=lambda: make_pipeline(PolynomialFeatures(2),LinearRegression())))
    print(s,'SVR lin meta',score(s,['ada','lr'],meta=lambda: SVR(kernel='linear',C=1,epsilon=0.3)))
    print(s,'SVR rbf meta',score(s,['ada','lr'],meta=lambda: make_pipeline(StandardScaler(),SVR(C=1,gamma=0.1,epsilon=0.3))))
