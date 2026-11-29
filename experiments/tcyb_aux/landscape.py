"""Recover the terminal recommendations for the lowest-numbered nominal Branin2 seed."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
root=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('budget_study',root/'kbs_equal_budget_20261129/run.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
torch=base.torch
p=json.loads((HERE/'protocol.json').read_text())
seed=p['branin2']['start']
base.P=dict(base.P,tasks={'branin2':{'source':'','first_seed':seed}},n=1)
base.B=p['budget']
base.PRICES=[p['branin2']['price']]
base.NOISE=p['noise']
def record(arm):
 name=f'branin2_{seed}_{arm}.json'
 if len(sys.argv)>2: return json.loads((Path(sys.argv[2])/name).read_text())
 with ZipFile(HERE/'trajectories.zip') as archive: return json.loads(archive.read(name))
result={'seed':seed}
for arm in ('full','reuse'):
 row=record(arm)
 study=base.Study('branin2',seed,'novel' if arm=='full' else arm)
 assert hashlib.sha256(study.x.numpy().tobytes()).hexdigest()==row['initial_x']
 assert hashlib.sha256(study.y.numpy().tobytes()).hexdigest()==row['initial_y']
 if arm=='full':
  result['initial']=study.x.flatten(0,1).tolist()
  grid=torch.linspace(0,1,81)
  y,x=torch.meshgrid(grid,grid,indexing='ij')
  result['gap_grid']=(study.opt-study.fun(torch.stack((x,y),-1))).tolist()
 xs=[torch.tensor(s['q']).unsqueeze(0) for s in row['steps']]
 ys=[torch.tensor(s['label'],dtype=study.y.dtype) for s in row['steps']]
 model=study.fit(torch.cat([study.x]+xs),torch.cat([study.y]+ys),len(xs))
 captured=[]
 objective=study.fun
 def capture(x):
  captured.append(x.detach().reshape(-1,2).tolist())
  return objective(x)
 study.fun=capture
 regret=study.regret(model,len(xs))
 assert abs(regret-row['regret'])<1e-9 and len(captured)==len(captured[0])==1
 result[arm]=dict(recommendation=captured[0][0],regret=regret,labels=row['labels'],pairs=[s['q'] for s in row['steps']])
(HERE/'landscape.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
