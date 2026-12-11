exec(open('/home/claude/w4/meta.py').read())
import sys
base=['ada','lr']
for s in (42,0):
    print(s,'base',round(score(s,base),5))
    for n in ['etc','gbr_lrinit','lgbm_lin','svr_qt','et_leaf5','rfc','lgbm_huber','logit']:
        if not avail(s,n): continue
        if n in ('etc','rfc','logit'):
            r=score(s,base+[n],meta=LinearRegression)
        else:
            r=score(s,base+[n])
        print(s,n,'single' ,round(score(s,[n],meta=LinearRegression),5),'+base',round(r,5))
