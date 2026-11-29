"""Verify complete paired blocks and reconstruct the auxiliary controller table."""
import json, sys
from pathlib import Path
import numpy as np
from run import jobs, P, HERE
def summarize(folder):
    records={}
    for task,seed,arm in jobs():
        r=json.loads((folder/f'{task}_{seed}_{arm}.json').read_text())
        assert (r['task'],r['seed'],r['arm'])==(task,seed,arm)
        assert r['labels']==24+len(r['steps'])
        assert np.isclose(r['initial_spend']+sum(x['cost'] for x in r['steps']),r['spent'])
        assert r['spent']<=r['budget']<r['spent']+r['next_cost']
        assert all(x['cost']>=P['feedback'] for x in r['steps'])
        if not arm.startswith('reuse'):
            assert np.isclose(sum(x['charge'] for x in r['steps']),r['loss'])
            allowance={'zero_loss':0.,'quarter_loss':.25}.get(arm,.5)
            assert 0<=r['loss']<=allowance+1e-8
            if arm!='no_price_cap':
                assert all(x['cost']<=x['reference_cost']+1e-8 for x in r['steps'])
            if arm!='no_gain_floor':
                assert all(x['gain']>=x['ref_gain']-1e-12 for x in r['steps'])
        path=';'.join(str(x['q']) for x in r['steps'])
        import hashlib
        records[task,seed,arm]={k:v for k,v in r.items() if k!='steps'}
        records[task,seed,arm]['path']=hashlib.sha256(path.encode()).hexdigest()
        records[task,seed,arm]['substitutions']=sum(s.get('index',0)!=0 for s in r['steps'])
    summary={}
    for task in ('branin2','hartmann6'):
        tab={}
        for arm in dict.fromkeys(a for t,s,a in records if t==task):
            rows=[r for (t,s,a),r in records.items() if (t,a)==(task,arm)]
            other='full'
            if arm in P['paired_reuse']:other='reuse_'+arm
            if arm.startswith('reuse_'):other='reuse'
            controls=[records[task,r['seed'],other] for r in rows]
            assert all(x['initial_x']==y['initial_x'] for x,y in zip(rows,controls))
            assert all(x['noise']!=y['noise'] or x['initial_y']==y['initial_y'] for x,y in zip(rows,controls))
            d=np.array([x['regret']-y['regret'] for x,y in zip(rows,controls)])
            ci=np.quantile(np.random.default_rng(20261129).choice(d,(100000,len(d))).mean(1),[.025,.975])
            tab[arm]=dict(n=len(rows),comparator=other,delta=d.mean(),ci=ci.tolist(),changed=sum(x['path']!=y['path'] for x,y in zip(rows,controls)),
                wins=int((d<0).sum()),ties=int((d==0).sum()),**{k:float(np.mean([r[k] for r in rows])) for k in ['regret','labels','spent','new_points','substitutions','loss']})
        summary[task]=tab
    return dict(complete=len(records),summary=summary,rows=list(records.values()))
if __name__=='__main__':
    s=summarize(Path(sys.argv[1]))
    (HERE/'endpoints.json').write_text(json.dumps(s,indent=1,allow_nan=False),encoding='utf-8')
