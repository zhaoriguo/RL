"""Recompute scalar moments and their certificates on six archived fitted beliefs."""
from pathlib import Path
import importlib.util,sys,json
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import expit
root=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('audit_base',root/'kbs_equal_budget_20261129/run.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
import frozen_decisions as fd
import methods_transfer as mt
torch=base.torch
@torch.no_grad()
def audit(path):
    saved=torch.load(path,weights_only=True)
    model=fd.VariationalPreferentialGP(saved['queries'],saved['responses'])
    if 'likelihood.sampler.base_samples' in saved['model']:
        model.likelihood.sampler.base_samples=saved['model']['likelihood.sampler.base_samples'].clone()
    model.load_state_dict(saved['model']);model.eval()
    hist=saved['queries'].flatten(0,1)
    v=json.loads(path.with_suffix('.json').read_text())
    t=v['iteration'];key=v['old_development_seed']*1000+t
    ref=torch.tensor(v['candidates'][:1]);pool=mt.general_pool(model,ref,key,6)
    Q=mt.online.evaluate(mt.online.ExpectedUtilityOfBestOption(model),pool).numpy()
    sites=torch.unique(torch.cat((hist,pool.flatten(0,1),torch.quasirandom.SobolEngine(6,scramble=True,seed=key).draw(256))),dim=0)
    sites,ids=torch.unique(torch.cat((sites,pool.flatten(0,1))),dim=0,return_inverse=True)
    i,j=ids[-2*len(pool):].reshape(-1,2).T
    post=model(sites);mu=post.mean.numpy(); C=post.covariance_matrix.numpy()
    i,j=i.numpy(),j.numpy();D=mu[i]-mu[j];sd=np.sqrt(np.maximum(0,C[i,i]+C[j,j]-2*C[i,j]));k=C[:,i]-C[:,j]
    def moment(z):
        p=expit(D+sd*z); return np.array([p,p*(1-p)])
    exact,_=quad_vec(lambda z:moment(z)*np.exp(-z*z/2)/np.sqrt(2*np.pi),-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)
    def score(m):
        pp,h=m;w=mu[:,None]*pp+k*h;l=mu[:,None]*(1-pp)-k*h
        return w.max(0)+l.max(0)-mu.max()
    g=score(exact); limit=exact[1]*np.ptp(k,axis=0)
    assert np.all(g>=-1e-10) and np.all(g<=limit+1e-10)
    errors={}
    for order in (8,12,24,48,96):
        nodes,w=np.polynomial.hermite.hermgauss(order)
        e=sum(weight*moment(z*np.sqrt(2)) for z,weight in zip(nodes,w/np.sqrt(np.pi)))
        err=np.abs(score(e)-g);gap=np.abs(e-exact)
        bound=gap[0]*np.ptp(mu)+gap[1]*np.ptp(k,axis=0)
        assert np.all(err<=bound+1e-10)
        errors[order]=[float(err.max()),float(bound.max())]
    prices=mt.costs(pool,hist,'access').numpy()
    eligible=(Q>=Q[0]-.10*float(model.covar_module.outputscale.sqrt())*(150-t)/150)&(g>=g[0])&(prices<=prices[0]+1e-12)&(prices>0)
    eligible[0]=True
    indices=[int(np.where(eligible,g/(10+z*prices),-np.inf).argmax()) for z in (.25,1,2,4,8)]
    return dict(state=path.stem,pool=len(g),eligible=int(eligible.sum()),zeros=int((np.abs(g)<1e-10).sum()),choice=indices,errors=errors,maxgain=float(g.max()))
rows=[audit(p) for p in sorted((root/'eubo_constrained_fusion/diagnostic').glob('*.pt'))]
assert len(rows)==6
Path(__file__).with_name('moments.json').write_text(json.dumps(rows,indent=1),encoding='utf-8')
print([(r['state'],r['pool'],r['eligible'],r['choice'],r['errors'][48][0]) for r in rows])
