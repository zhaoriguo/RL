"""Regenerate the new ReVO paper figures with Python, NumPy, and Matplotlib.
Run from any directory. Empirical values come from the archived reporting tables.
"""
from itertools import product
from pathlib import Path
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, GOLD, INK, MUTED = "#305582", "#087e76", "#ad6325", "#182d40", "#536779"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a6b5bc", "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(ROOT / "figures" / (name + ".pdf"), bbox_inches="tight", pad_inches=.06,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def table(name):
    rows = []
    for line in (ROOT / "generated" / ("tab_" + name + ".tex")).read_text().splitlines():
        if not line.rstrip().endswith(r"\\") or "&" not in line:
            continue
        line = re.sub(r"\\textbf\{([^}]*)\}", r"\1", line)
        rows.append([v.strip() for v in line.strip()[:-2].split("&")])
    return rows[1:]


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec="#bfccd1"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.014",
                                linewidth=.8, facecolor=fc, edgecolor=ec))


def label(ax, x, y, s, size=8, color=INK, bold=False, ha="left"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
            weight="semibold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=color,
                                                         shrinkA=0, shrinkB=0, lw=1))


def intro():
    fig, ax = canvas(3.65, 2.72)
    label(ax, .02, .95, "Five sites share a 15-unit budget", 10, bold=True)
    label(ax, .02, .865, "One visit costs 1 unit. One expert check costs 5.", 7.5)
    for j, (x, col, title, footer, acc) in enumerate([
        (.014, BLUE, "Majority vote", "15 visits", "78.4%"),
        (.518, TEAL, "Visit + verify", "5 visits + 2 checks", "82.0%")]):
        box(ax, x, .139, .464, .644, "#f4f7f9" if j == 0 else "#edf7f4")
        label(ax, x+.025, .704, title, 9, col, True)
        for site in range(5):
            xx=x+.053+site*.085
            ax.add_patch(Rectangle((xx-.024,.548),.048,.055,fc="white",ec=MUTED,lw=.7))
            ax.add_patch(Polygon([(xx-.031,.603),(xx-.018,.635),(xx+.018,.635),(xx+.031,.603)],
                                 closed=True,fc=col,ec=col,lw=.6))
            ax.add_patch(Rectangle((xx-.005,.548),.013,.028,fc=MUTED,ec="none"))
            # Each dot is a distinct visit. Diamonds mark remote expert checks.
            for visit in range(3 if j == 0 else 1):
                ax.scatter(xx, .472-.055*visit, s=13, color=col)
            if j and site in (1,3):
                ax.scatter(xx, .386, s=28, marker="D", color=GOLD)
        label(ax,x+.024,.285,footer,7.2,col,True)
        ax.plot([x+.025,x+.435],[.22,.22],color="#bbcbd0",lw=.65)
        label(ax,x+.025,.178,acc,12,col,True)
    label(ax,.02,.075,"ReVO prices the next visit against the option to check.",7.1,TEAL,True)
    save(fig,"fig_intro")


def method():
    fig, ax = canvas(7.0, 2.87)
    stages=[(.012,.275,"1   Feasible visits",BLUE,"#eff4fa"),
            (.351,.290,"2   Price each plan",TEAL,"#edf7f4"),
            (.703,.283,"3   Verify and learn",GOLD,"#fbf5ed")]
    for x,w,t,c,fc in stages:
        box(ax,x,.22,w,.70,fc)
        label(ax,x+.015,.85,t,9.6,c,True)
    label(ax,.028,.74,"Workers and task sites",8)
    workers=[(.052,.57),(.063,.43),(.049,.31)]
    sites=[(.222,.59),(.219,.405)]
    for i,j in [(0,0),(1,0),(1,1),(2,1)]:
        ax.plot([workers[i][0],sites[j][0]],[workers[i][1],sites[j][1]],c="#a6baca",lw=1)
    ax.scatter(*zip(*workers),s=45,color=BLUE,zorder=2)
    ax.scatter(*zip(*sites),s=52,color=TEAL,marker="s",zorder=2)
    label(ax,.083,.276,"Capacity and distance",7.3)
    arrow(ax,.294,.56,.344,.56)
    label(ax,.366,.74,r"Try each price $\lambda$ on the grid",8)
    inset=ax.inset_axes([.381,.391,.140,.23])
    inset.plot([.50,.75,1],[.75,.75,1],lw=2,c=TEAL)
    inset.plot([.5,1],[.5,1],ls=":",lw=.8,c=MUTED)
    inset.set(xticks=[.5,1],yticks=[.75,1],xlim=(.49,1.02),ylim=(.45,1.04))
    inset.tick_params(labelsize=5.9,pad=1,length=2)
    inset.set_xlabel("confidence",fontsize=6,labelpad=-1)
    label(ax,.534,.55,"Option\nvalue",7.6,TEAL,True)
    label(ax,.365,.268,"Score the plan at the round budget",7.4)
    arrow(ax,.648,.56,.696,.56)
    label(ax,.719,.74,"Observe the purchased votes",8)
    for y,m,word,c in [(.586,.62,"check first",GOLD),(.45,.94,"retain",TEAL)]:
        ax.add_patch(Rectangle((.722,y-.019),.097,.038,color="#dbe4e6"))
        ax.add_patch(Rectangle((.722,y-.019),.097*m,.038,color=c))
        label(ax,.826,y,f"{m:.2f}   {word}",7.4,c,True)
    label(ax,.719,.324,"Clamp verified labels.",7.6)
    label(ax,.719,.262,"Update worker beliefs.",7.6)
    ax.plot([.853,.853,.153],[.213,.124,.124],lw=1,c=BLUE)
    arrow(ax,.153,.124,.153,.21,BLUE)
    label(ax,.5,.055,"Worker estimates and remaining budget enter the next round",8,BLUE,True,"center")
    save(fig,"fig_method")


def panel(ax, title):
    ax.set_title(title,loc="left",fontsize=9.2,weight="semibold",pad=7)
    ax.grid(axis="y",linewidth=.5,color="#dbe2e5")
    ax.tick_params(labelsize=7.2)


def agreement():
    rows=table("real")[:-1]
    pred,obs,model,naive=np.array([[float(r[i]) for i in (4,3,5,6)] for r in rows]).T
    fig,(a,b)=plt.subplots(1,2,figsize=(6.8,2.35),layout="constrained")
    panel(a,"(a) Agreement slope across label sets")
    a.plot([0,.95],[0,.95],"--",color=MUTED,lw=.9)
    a.scatter(pred,obs,c=TEAL,s=22,edgecolor="white",lw=.45,zorder=3)
    for name in ("trec2011","fej2013"):
        i=next(i for i,r in enumerate(rows) if r[0]==name)
        a.annotate(name,(pred[i],obs[i]),xytext=(4,3),textcoords="offset points",fontsize=7)
    a.set(xlabel="Predicted slope",ylabel="Observed slope",xlim=(0,1.05),ylim=(-.08,1.82))
    panel(b,"(b) Prediction error on the same sets")
    order=np.argsort(naive-model)
    b.bar(np.arange(len(rows)),(naive-model)[order],color=np.where((naive-model)[order]>=0,TEAL,GOLD),width=.76)
    b.axhline(0,c=INK,lw=.8)
    b.set(xlabel="Label sets, ordered by error reduction",ylabel="Reduction in mean absolute error",xticks=[0,11,22],xticklabels=["1","12","23"])
    save(fig,"fig_agreement_data")
    print("MAE improvement:",sum(model<naive),"of",len(rows))


def estimate(cell):
    return [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?",cell)]


def outcomes():
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.0,2.60),layout="constrained")
    for ax,title in zip((a,b,c),("(a) Fixed-design comparison","(b) Real-answer replay","(c) Harder worker pools")):
        panel(ax,title)
        ax.axhline(0,c=MUTED,ls="--",lw=.85)
    for ax,source,indices in [(a,"adaptive",(-1,)),(b,"replay",(-2,-1))]:
        rows=table(source)
        for k,idx in enumerate(indices):
            x=np.arange(len(rows))+(k-.5*(len(indices)-1))*.17
            mid,lo,hi=np.array([estimate(r[idx]) for r in rows]).T
            ax.errorbar(x,mid,yerr=[mid-lo,hi-mid],fmt="o" if idx==-1 else "s",color=TEAL if idx==-1 else BLUE,ms=4,capsize=2,lw=1.2,label="Best fixed" if idx==-1 else "Three votes")
        ax.set_xticks(np.arange(len(rows)),[r[0] for r in rows])
        ax.set_xlabel("Expert cost (crowd answers)")
    a.set_ylabel("ReVO accuracy gain (points)")
    b.legend(fontsize=6.6,frameon=False,loc="upper right")
    rows=table("scenarios")
    for k,(marker,col,name) in enumerate([("o",BLUE,"40% spam"),("s",GOLD,"Clustered"),("^",TEAL,"Drift")]):
        mid,lo,hi=np.array([estimate(r[-1]) for r in rows[3*k:3*k+3]]).T
        x=np.arange(3)+(k-1)*.18
        c.errorbar(x,mid,yerr=[mid-lo,hi-mid],fmt=marker,color=col,ms=4,capsize=2,lw=1,label=name)
    c.set(xticks=[0,1,2],xticklabels=["5","10","20"],xlabel="Expert cost (crowd answers)",ylim=(-2.4,3.9))
    c.legend(loc="upper left",fontsize=6,frameon=False,ncol=2,columnspacing=.5)
    save(fig,"fig_effects")


def allocation():
    rows=table("adaptive")
    allocation_rows=table("adaptive_use")
    prices=np.array([int(r[0]) for r in rows])
    assert list(prices)==[int(r[0]) for r in allocation_rows]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.85,2.45),layout="constrained")
    panel(a,"(a) Accuracy at the same budget")
    for idx,colour,marker,name in [(1,MUTED,"x","Three votes"),(2,GOLD,"^","Two votes"),
                                    (3,BLUE,"s","One vote"),(4,TEAL,"o","ReVO")]:
        a.plot(prices,[float(r[idx]) for r in rows],marker=marker,ms=4,lw=1.7 if idx==4 else 1,
               ls="-" if idx==4 else "--",color=colour,label=name)
    a.set(xlabel="Expert cost (crowd answers)",ylabel="Accuracy (%)",xticks=[3,5,8,10,15,20])
    a.legend(ncol=2,fontsize=6.5,frameon=False)
    panel(b,"(b) Purchases per 100 tasks")
    x=np.arange(len(prices))
    visits=[100*float(r[1]) for r in allocation_rows]
    checks=[float(r[2]) for r in allocation_rows]
    b.bar(x-.18,visits,.35,color=BLUE,label="Crowd visits")
    b.bar(x+.18,checks,.35,color=GOLD,label="Expert checks")
    b.set(xlabel="Expert cost (crowd answers)",ylabel="Number purchased",xticks=x,xticklabels=prices)
    b.legend(ncol=2,frameon=False,fontsize=6.5,loc="upper left")
    b.set_ylim(0,235)
    save(fig,"fig_adaptive")


def bayes_accuracy(accuracies):
    """Bayes decision accuracy by joint enumeration of a uniform binary truth and all reports."""
    total=0.
    for reports in product((0,1),repeat=len(accuracies)):
        joint=[.5*np.prod([p if a==truth else 1-p for a,p in zip(reports,accuracies)]) for truth in (0,1)]
        total+=max(joint)
    return total


def boundary():
    workers=np.arange(55,91)/100
    experts=np.arange(70,101)/100
    costs=np.array([2,3,5,8,10,15,20])
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.56),layout="constrained",sharey=True)
    d=np.zeros((len(costs),len(experts),len(workers)))
    for i,p in enumerate(workers):
        baseline=bayes_accuracy([p,p,p])
        for j,e in enumerate(experts):
            single=bayes_accuracy([p])
            checked=bayes_accuracy([p,e])
            f=np.minimum(1.,2/costs)
            d[:,j,i]=100*((1-f)*single+f*checked-baseline)
            expected=100*(p+f*max(0,e-p)-p*p*(3-2*p))
            np.testing.assert_allclose(d[:,j,i],expected,rtol=0,atol=1e-10)
    norm=TwoSlopeNorm(vmin=-10,vcenter=0,vmax=30)
    for ax,c,letter in zip(axes,(3,5,10),"abc"):
        z=d[np.where(costs==c)[0][0]]
        im=ax.pcolormesh(workers,experts,z,cmap="BrBG",norm=norm,shading="nearest",rasterized=True)
        ax.contour(workers,experts,z,levels=[0],colors=INK,linewidths=1)
        ax.set_title(f"({letter}) Expert cost = {c}",fontsize=9,loc="left",weight="semibold")
        ax.set(xlabel="Worker accuracy",xticks=[.55,.7,.85],yticks=[.7,.8,.9,1.0])
    axes[0].set_ylabel("Expert accuracy")
    cb=fig.colorbar(im,ax=axes,shrink=.85,pad=.025)
    cb.set_label("Gain (points)",fontsize=8)
    save(fig,"fig_expert_boundary")
    print("Exact design comparisons:",d.size,"range",d.min(),d.max())


if __name__=="__main__":
    intro()
    method()
    agreement()
    outcomes()
    allocation()
    boundary()
