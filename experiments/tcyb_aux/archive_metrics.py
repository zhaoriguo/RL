"""Extract stored confirmation trajectories, using the input manifest from the completed test."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
folder=Path(sys.argv[1])/'confirmation2_20261125'
s=json.loads((folder/'confirmation_result.json').read_text())
out={}
for arm in ['novel','analytic_eubo','qeubo']:
 blocks=[]
 for i in range(128):
    key=f'{arm}_s{11625000+i}'
    path=folder/'attempts'/key/'result.json'
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==s['input_sha256'][key]
    rr=json.loads(raw)['records'];assert len(rr)==151
    b={k:[r[k] for r in rr] for k in ['regret','total_interaction_cost']}
    if arm=='novel':
        ds=[r['acquisition_diagnostics'] for r in rr[:-1]]
        for k in ['feasible_count','index','reference_cost','cost','cumulative_standardized_eubo_loss','selected_gain','reference_gain','novel_endpoints']:
            b[k]=[d[k] for d in ds]
    blocks.append(b)
 out[arm]={k:np.mean([b[k] for b in blocks],axis=0).tolist() for k in ('regret','total_interaction_cost')}
 if arm=='novel':
    D={k:np.array([b[k] for b in blocks]) for k in blocks[0] if k not in out[arm]}
    assert np.all(D['cost']<=D['reference_cost']+1e-10) and np.all(D['selected_gain']>=D['reference_gain']-1e-10)
    L=D['cumulative_standardized_eubo_loss']
    assert L.max()<=.50000001 and np.diff(L,axis=1).min()>=-1e-12
    out['diagnostics']=dict(sub=(D['index']!=0).mean(0).tolist(),multiple=(D['feasible_count']>1).mean(0).tolist(),
         shortfall=L.mean(0).tolist(),same_state_saving=(D['reference_cost']-D['cost']).mean(0).tolist(),
         total_decisions=L.size,max_loss=L.max(),one_new=(D['novel_endpoints']==1).mean())
Path(__file__).with_name('archive_metrics.json').write_text(json.dumps(out),encoding='utf-8')
