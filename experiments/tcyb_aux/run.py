"""Run the prespecified one-factor suite using the archived study harness; pass its outputs directory as argv[1]."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/'protocol.json').read_text())
def jobs():
    for i in range(12):
        for task in ('branin2','hartmann6'):
            if i >= P[task]['n']:
                continue
            arms = P['controls'] + P['branin_conditions' if task=='branin2' else 'hartmann_conditions']
            if task=='branin2':
                arms += ['reuse_'+a for a in P['paired_reuse']]
            for arm in arms:
                yield task,P[task]['start']+i,arm

def worker(root,task,seed,arm):
    spec=importlib.util.spec_from_file_location('budget_study',root/'kbs_equal_budget_20261129'/'run.py')
    base=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    import methods_transfer as mt
    torch=base.torch
    level=P[task]['price']
    condition=arm.removeprefix('reuse_')
    cash=P['larger_budget'] if condition=='larger_budget' else P['budget']
    noise=P['noise']*({'low_noise':.5,'high_noise':2}.get(condition,1))
    base.P=dict(base.P,tasks={task:{'source':'','first_seed':seed}},n=1)
    base.B=cash
    base.PRICES=[level]
    base.NOISE=noise
    study=base.Study(task,seed,'reuse' if arm.startswith('reuse') else 'novel')
    x,y=study.x,study.y
    paid=24*10+level*study.initial
    L=0.
    steps=[]
    def digest(v):
        return hashlib.sha256(v.detach().numpy().tobytes()).hexdigest()
    ih,iy=digest(x),digest(y)
    while True:
        t=len(steps)
        assert t<150
        model=study.fit(x,y,t)
        base.h.seed_all(seed,3000+t)
        history=x.flatten(0,1)
        if arm.startswith('reuse'):
            q,_=base.reuse_query(model,torch.unique(history,dim=0),study.d,seed,t)
            meta={}
        else:
            ref=mt.online.get_new_suggested_query('analytic_eubo',model,2,study.d,mt.NOISE,'variational_preferential_gp')
            key=seed*1000+t
            with torch.no_grad():
                pool=mt.general_pool(model,ref,key,study.d)
                if arm=='no_local': pool=torch.cat((pool[:1],pool[33:]))
                if arm=='no_cross': pool=pool[:48]
                Q=mt.online.evaluate(mt.online.ExpectedUtilityOfBestOption(model),pool)
                sites=torch.cat((history,pool.flatten(0,1),torch.quasirandom.SobolEngine(study.d,scramble=True,seed=key).draw(64 if arm=='sites64' else 256)))
                G=mt.online.query_gains(model,pool,torch.unique(sites,dim=0),order=12 if arm=='gh12' else 48,validate=False)
                price=10+(1 if arm=='blind_price' else level)*base.costs(pool,history,'access')
                scale=float(model.covar_module.outputscale.sqrt())
                cap={'zero_loss':0.,'quarter_loss':.25}.get(arm,.5)
                eps=min(.10*scale*(150-t)/150,max(0,cap-L)*scale)
                ok=Q>=Q[0]-eps
                if arm!='no_gain_floor': ok=ok & (G>=G[0])
                if arm!='no_price_cap': ok=ok & (price<=price[0]+1e-12)
                if arm!='allow_cached':
                    ok=ok & (~(pool.unsqueeze(-2)==history).all(-1).any(-1)).any(-1)
                ok[0]=True
                score=G if arm=='gain_only' else -price if arm=='cheapest' else G/price
                i=int(score.masked_fill(~ok,-torch.inf).argmax())
                q=pool[i].unsqueeze(0)
                charge=max(0.,float(Q[0]-Q[i]))/scale
                meta=dict(index=i,feasible=int(ok.sum()),gain=float(G[i]),ref_gain=float(G[0]),charge=charge,
                          reference_cost=float(10+level*base.costs(pool[:1],history,'access')[0]))
        q=q.detach()
        cost=10+level*float(base.costs(q,history,'access'))
        if paid+cost>cash: break
        if meta: L+=charge
        z=study.feedback(q,t)
        steps.append(dict(q=q[0].tolist(),label=z.tolist(),cost=cost,**meta))
        paid+=cost
        x,y=torch.cat([x,q]),torch.cat([y,z])
    r=study.regret(model,t)
    assert paid<=cash<paid+cost and r>=-2e-5 and L<=.50000001
    return dict(task=task,seed=seed,arm=arm,price=level,noise=noise,budget=cash,initial_x=ih,initial_y=iy,
                initial_spend=24*10+level*study.initial,spent=paid,labels=len(y),new_points=len(torch.unique(x.flatten(0,1),dim=0)),
                regret=r,next_cost=cost,loss=L,steps=steps)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('job',nargs='*')
    a=parser.parse_args()
    a.destination.mkdir(parents=True,exist_ok=True)
    if a.job:
        task,seed,arm=a.job
        path=a.destination/f'{task}_{seed}_{arm}.json'
        if not path.exists():
            row=worker(a.archive,task,int(seed),arm)
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(row,allow_nan=False),encoding='utf-8')
            os.replace(temp,path)
        return
    def launch(job):
        task,seed,arm=job
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1' if arm.startswith('reuse') else '2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        path=a.destination/f'{task}_{seed}_{arm}.log'
        with path.open('a') as f:
            proc=subprocess.run([sys.executable,'-B',__file__,str(a.archive),str(a.destination),task,str(seed),arm],
                env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
        return proc.returncode
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures={pool.submit(launch,j):j for j in jobs()}
        failures=[]
        for f in as_completed(futures):
            if f.result(): failures.append(futures[f]); print('failed',futures[f],flush=True)
    print('complete',len(futures),'failures',failures,flush=True)
    if failures: sys.exit(1)
if __name__=='__main__': main()
