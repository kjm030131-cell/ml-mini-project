exec(open('/home/claude/w4/meta.py').read())
_load=load
K=np.arange(3,9)
def mk(kind):
    def l(seed,name,f):
        d=np.load(f'/home/claude/w4/c{seed}/{name}_f{f}.npz'); o,t=d['oof'],d['test']
        if o.shape[1]==6:
            if kind=='ev': return (o@K)[:,None],(t@K)[:,None]
            if kind=='ev_ext': g=lambda P: np.c_[P@K, P[:,:2].sum(1), P[:,4:].sum(1)]; return g(o),g(t)
            if kind=='argmax': return K[o.argmax(1)][:,None].astype(float),K[t.argmax(1)][:,None].astype(float)
        return o,t
    return l
for kind in ['ev','ev_ext','argmax']:
    load=mk(kind)
    for s in (42,0):
        for n in ['etc','rfc','logit']:
            if not avail(s,n): continue
            print(kind,s,n,'single',round(score(s,[n],meta=LinearRegression),5),'+base pos',round(score(s,['ada','lr',n]),5),'unc',round(score(s,['ada','lr',n],meta=LinearRegression),5))
