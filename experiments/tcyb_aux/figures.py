"""Vector schematics and quantitative exhibits for the manuscript."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon,FancyArrowPatch
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#283747','text.color':'#203341','pdf.fonttype':42})
navy='#1c4558';teal='#128277';amber='#b15a29';blue='#4b72a4';pale='#edf5f4';sand='#fcf1e5';slate='#536b78'
def save(fig,name):
 fig.savefig(OUT/f'tcyb_{name}.pdf',bbox_inches='tight',pad_inches=.07)
 plt.close(fig)
def card(ax,x,y,w,h,face,edge='#bdcdd1'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.014,rounding_size=0.14',lw=.8,facecolor=face,edgecolor=edge))
def txt(ax,x,y,s,size=9,color=navy,bold=False,**kw):
 ax.text(x,y,s,va='center',fontsize=size,color=color,weight='bold' if bold else 'normal',**kw)
def arrow(ax,x,y,X,Y,color=slate):
 ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=10,color=color,lw=1.15))
def vessel(ax,x,y,variant,color):
 z=np.linspace(0,1,100)
 w=[.14+.25*np.sin(np.pi*z)**1.2+.07*z,.15+.25*np.exp(-((z-.36)/.27)**2)+.03*z,.15+.26*np.sin(np.pi*z*.97)**.75][variant]
 pts=np.r_[np.c_[x-w,y+z],np.c_[x+w[::-1],y+z[::-1]]]
 ax.add_patch(Polygon(pts,closed=True,facecolor=color,edgecolor=navy,lw=.8))
 ax.plot([x-w[-1],x+w[-1]],[y+1,y+1],color=navy,lw=1.5)
def schematic():
 fig,ax=plt.subplots(figsize=(3.6,2.55));ax.set(xlim=(0,6.2),ylim=(0,5.15));ax.axis('off')
 for x,style,name,status,c in [(.1,0,'A','cached','#a0d2c9'),(2.1,1,'B','new','#f0b177'),(4.1,2,'C','new','#f4c691')]:
  card(ax,x,2.95,1.83,1.84,pale if style==0 else sand);vessel(ax,x+.9,3.53,style,c)
  txt(ax,x+.92,3.22,name+'  '+status,7.4,bold=True,ha='center')
 for i,(pair,count) in enumerate([('B vs. C',2),('A vs. B',1),('Two cached',0)]):
  y=2.49-i*.62;txt(ax,.10,y,pair,7.2);left=2.0
  ax.barh(y,.55,left=left,height=.26,color=blue)
  if count: ax.barh(y,24*count*.055,left=left+.55,height=.26,color='#df9d64')
  txt(ax,left+(10+24*count)*.055+.15,y,str(10+24*count),7.3,bold=True)
 txt(ax,.1,.50,'■',9,blue);txt(ax,.39,.50,'judgment',6.8)
 txt(ax,2.04,.50,'■',9,'#df9d64');txt(ax,2.35,.50,'first production',6.8)
 save(fig,'motivation')
 fig,ax=plt.subplots(figsize=(8.3,3.35));ax.set(xlim=(0,14),ylim=(0,5.45));ax.axis('off')
 txt(ax,.12,5.18,'(a)  Select a comparison on the current belief and cache',10,bold=True)
 boxes=[(.15,2.0,'Current state','Fit belief to\npaid labels'),(2.72,2.20,'Reference pair','Optimize\nanalytic EUBO'),(5.48,2.1,'Proposal pool','Perturb pairs;\nattach anchors'),(8.15,2.36,'Eligible pairs','Check quality, gain,\nprice and novelty'),(11.08,2.60,'Chosen query','Maximize estimated\ngain per paid unit')]
 for i,(x,w,title,body) in enumerate(boxes):
  card(ax,x,3.05,w,1.58,pale if i in (0,4) else '#f1f4f8')
  txt(ax,x+w/2,4.16,title,8.0,bold=True,ha='center');txt(ax,x+w/2,3.54,body,7.1,ha='center')
  if i<len(boxes)-1:arrow(ax,x+w+.04,3.85,boxes[i+1][0]-.04,3.85)
 txt(ax,.12,2.49,'(b)  Apply the hard spending limit',10,bold=True)
 card(ax,.18,.40,3.14,1.53,'#f4f5f5');txt(ax,.38,1.55,'Unaffordable',8.2,bold=True);txt(ax,.38,.90,'Return posterior-mean\nmaximizer.',7.3)
 card(ax,4.0,.40,3.46,1.53,sand);txt(ax,4.19,1.55,'Affordable',8.2,bold=True);txt(ax,4.19,.90,'Pay for new endpoints\nand one judgment.',7.3)
 card(ax,8.13,.40,5.53,1.53,pale);txt(ax,8.34,1.55,'Next decision epoch',8.2,bold=True);txt(ax,8.34,.90,'Observe winner. Update the belief, cache\nand both ledgers.',7.3)
 arrow(ax,7.52,1.23,8.06,1.23)
 ax.plot([12.45,12.45],[3.04,2.22],color=slate,lw=1)
 ax.plot([1.75,12.45],[2.22,2.22],color=slate,lw=1)
 arrow(ax,1.75,2.23,1.75,1.93);arrow(ax,5.75,2.23,5.75,1.93)
 save(fig,'method')
def dynamics():
 d=json.loads((HERE/'archive_metrics.json').read_text())
 fig,axes=plt.subplots(1,3,figsize=(8.3,2.65),layout='constrained')
 for a,name,c,ls in [('novel','Proposed',teal,'-'),('analytic_eubo','Analytic EUBO',blue,'--'),('qeubo','qEUBO',amber,':')]:
  v=d[a];axes[0].plot(v['regret'],c=c,ls=ls,label=name,lw=1.65)
 for a,c,ls in [('analytic_eubo',blue,'--'),('qeubo',amber,':')]:
  axes[1].plot(np.array(d[a]['total_interaction_cost'])-d['novel']['total_interaction_cost'],c=c,ls=ls,lw=1.7)
 di=d['diagnostics']; axes[2].plot(np.arange(1,151),di['shortfall'],c=teal,lw=1.8)
 axes[2].axhline(.5,ls=':',color=slate)
 for ax,title,y in zip(axes,['(a) Recommendation','(b) Spending saved','(c) Surrogate charge'],['Mean raw regret','Cost vs. proposed (units)','Mean cumulative shortfall']):
  ax.set(title=title,xlabel='Adaptive judgments',ylabel=y);ax.grid(axis='y',alpha=.16)
 axes[0].set_yscale('log');axes[0].legend(fontsize=6.8,frameon=False)
 save(fig,'dynamics')
def landscape():
 from matplotlib.colors import ListedColormap, BoundaryNorm
 data=json.loads((HERE/'landscape.json').read_text())
 z=np.array(data['gap_grid'])
 levels=[0,.03,.1,.25,.5,1,2,4,8,16]
 cmap=ListedColormap(['#205b69','#397f86','#6a9f94','#9eb6a3','#c9cbb1','#e3d6b5','#ecdec8','#f4e8d9','#fbf4ea'])
 cmap.set_over('#fffbf5')
 grid=np.linspace(0,1,len(z));init=np.array(data['initial'])
 fig,axs=plt.subplots(1,2,figsize=(7.3,3.65),layout='constrained',sharey=True)
 for ax,key,title in zip(axs,['full','reuse'],['(a) Full controller','(b) Simple reuse']):
  r=data[key];pairs=np.array(r['pairs'])
  bg=ax.contourf(grid,grid,z,levels=levels,cmap=cmap,norm=BoundaryNorm(levels,cmap.N),extend='max')
  ax.contour(grid,grid,z,levels=[.1,.5,2,8],colors='#69837b',alpha=.55,linewidths=.45)
  ax.scatter(init[:,0],init[:,1],s=6,color='#40525b',alpha=.4,lw=0)
  for pair in pairs:
   ax.plot(pair[:,0],pair[:,1],color='#553547',lw=.8,alpha=.72)
  ends=pairs.reshape(-1,2)
  ax.scatter(ends[:,0],ends[:,1],s=13,c='#fffaf4',edgecolors='#413045',lw=.7)
  x,y=r['recommendation'];ax.scatter(x,y,s=90,marker='*',facecolor='#ffad45',edgecolor='#2c2533',lw=.9,zorder=10)
  ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='Normalized design coordinate 1',xticks=[0,.5,1],yticks=[0,.5,1])
  ax.set_title(title+'  |  '+str(r['labels'])+' judgments',loc='left',fontsize=9)
 axs[0].set_ylabel('Normalized design coordinate 2')
 handles=[Line2D([],[],ls='',marker='.',color='#526067',label='Initialization'),Line2D([],[],color='#553547',lw=1,marker='o',ms=4,mfc='white',label='Purchased pair'),Line2D([],[],ls='',marker='*',ms=9,mec='#2c2533',mfc='#ffad45',label='Recommendation')]
 fig.legend(handles=handles,loc='outside lower center',ncols=3,frameon=False,fontsize=8)
 bar=fig.colorbar(bg,ax=axs,shrink=.86,pad=.02,ticks=[0,.1,.5,2,8])
 bar.set_label('True standardized regret',fontsize=8)
 save(fig,'landscape')

def auxfig():
 s=json.loads((HERE/'endpoints.json').read_text())['summary']; b=s['branin2']
 keys=['allow_cached','no_gain_floor','no_price_cap','gain_only','cheapest','zero_loss','quarter_loss','no_local','no_cross','sites64','gh12','blind_price']
 labels=['Allow cached-only','Drop gain floor','Drop price cap','Rank by gain','Rank by lowest cost','Zero loss allowance','Halve loss allowance','Remove perturbations','Remove cross-pairs','64 extra sites','12 quadrature nodes','Score at unit tariff']
 fig,(ax,ay)=plt.subplots(1,2,figsize=(8.15,3.55),gridspec_kw={'width_ratios':[1.7,1]},layout='constrained')
 for j,k in enumerate(keys):
  m=b[k];y=len(keys)-j
  ax.plot(m['ci'],[y,y],color=slate,lw=1.2);ax.scatter(m['delta'],y,s=22,facecolor=teal,edgecolor=navy,lw=.5,zorder=4)
  ay.barh(y,m['changed'],.55,color=teal if m['changed'] else '#b8c8ce')
  ay.text(m['changed']+.14,y,str(m['changed']),va='center',fontsize=7)
 ax.axvline(0,ls=':',color=amber);ax.set_yticks(range(1,13),labels[::-1],fontsize=8);ax.set_xlabel('Mean regret difference vs. full');ax.set_title('(a) Paired effect',loc='left')
 ay.set_yticks([]);ay.set(xlim=(0,13.5),xlabel='Changed runs (of 12)');ay.set_title('(b) Action-path changes',loc='left')
 for a in (ax,ay):a.set_ylim(.2,12.8);a.grid(axis='x',alpha=.15)
 save(fig,'ablations')
 fig,axes=plt.subplots(1,2,figsize=(8,2.7),layout='constrained')
 for j,k in enumerate(['low_noise','full','high_noise','larger_budget']):
  other='reuse' if k=='full' else 'reuse_'+k
  for ax,field in zip(axes,['regret','labels']):
   ax.bar(j-.18,b[k][field],width=.32,color=teal,label='Proposed' if j==0 else None)
   ax.bar(j+.18,b[other][field],width=.32,color='#dc9c6b',label='Reuse' if j==0 else None)
 for i,ax in enumerate(axes):
  ax.set_xticks(range(4),['Half noise','Nominal','Double noise','Budget 2000'],rotation=12,fontsize=8)
  ax.set_ylabel(['Standardized regret','Purchased judgments'][i]);ax.set_title(['(a) Final recommendation','(b) Feedback allocation'][i],loc='left');ax.grid(axis='y',alpha=.15)
 axes[0].legend(frameon=False,fontsize=7)
 save(fig,'stress')
 rows=json.loads((HERE/'endpoints.json').read_text())['rows']
 by={(r['seed'],r['arm']):r for r in rows if r['task']=='branin2'}
 seeds=sorted({seed for seed,_ in by})
 matrix=np.array([[by[seed,k]['regret']-by[seed,'full']['regret'] for seed in seeds] for k in keys])
 from matplotlib.colors import SymLogNorm,LinearSegmentedColormap
 cmap=LinearSegmentedColormap.from_list('paired',['#146b70','#d1e7e4','#fafafa','#f0c8ab','#a64220'])
 ceiling=max(np.max(np.abs(matrix)),.002)
 fig,ax=plt.subplots(figsize=(7.05,3.65),layout='constrained')
 im=ax.imshow(matrix,aspect='auto',interpolation='nearest',cmap=cmap,norm=SymLogNorm(linthresh=.002,vmin=-ceiling,vmax=ceiling))
 ax.set_xticks(range(len(seeds)),[str(s)[-2:] for s in seeds],fontsize=8)
 ax.set_yticks(range(len(keys)),labels,fontsize=8)
 ax.set_xlabel('Last two digits of Branin2 seed (34811000–34811011)')
 for i,k in enumerate(keys):
  for j,seed in enumerate(seeds):
   if by[seed,k]['path']==by[seed,'full']['path']:
    ax.plot(j,i,'.',ms=2.8,color='#51656b')
 cbar=fig.colorbar(im,ax=ax,shrink=.85,pad=.035)
 cbar.set_label('Regret difference')
 save(fig,'seedmap')
if __name__=='__main__':
 schematic();dynamics();landscape()
 if (HERE/'endpoints.json').exists():auxfig()
