"""Rebuild the paper's figures from the saved results. usage: make_figures.py [RESULTS_DIR] [FIGURE_DIR]"""
import os, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]

def apply_figure_style(sizes=(9, 8, 7)):
    a, b, c = sizes
    matplotlib.rcParams.update({"font.family": "sans-serif", "font.size": b, "axes.titlesize": a, "axes.labelsize": a,
        "axes.titlelocation": "left", "xtick.labelsize": b, "ytick.labelsize": b, "legend.fontsize": b, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

def panel_letter(ax, s, dx=-.12): ax.text(dx, 1.04, s, transform=ax.transAxes, weight="bold", fontsize=10)

import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(9, 8, 7))
B=os.path.abspath(sys.argv[1] if len(sys.argv)>1 else ROOT/'results'); O=os.path.abspath(sys.argv[2] if len(sys.argv)>2 else ROOT/'figures'); os.makedirs(O,exist_ok=True); os.chdir(O)
GREY,ORG,RED,BLUE,LB,GRN='#b8bcc2','#e08e2b','#a3262a','#1f5fa8','#8fb8de','#3b8f6b'
D=pd.read_csv(B+'/tables/day_metrics.csv'); S=D.groupby(['config','seed']).mean().reset_index(); M=S.groupby('config').mean()
NAME={'none':'Policy only','single':'Single-step','H3':'Horizon','H3R':'Horizon + reserve','H3F':'Horizon + fairness','H3RF':'Full (3 h)','H6RF':'Full (6 h)','H12RF':'Full (12 h)','H24RF':'Full (24 h)','H24RF_pf':'Full (24 h), perfect forecast'}
R=pd.read_csv(B+'/tables/day_replay.csv'); best=60*R.best_n.mean(); floor=60*R.unprev_n.mean()
def save(fig,n,w):
    fig.savefig(n+'.png'); print(n); plt.close(fig)
def runs(c): return [r for s in range(10) for r in json.load(open(f'{B}/exp/{c}/seed{s}.json'))]
# ---- Fig 2 violations by cause
# Methods:
# 1. Ten trained policies, ten held-out days each; every AC-violated hour counted as 60 minutes.
# 2. Each hour classed with AC power flow: floor still attainable at the realised state, lost through earlier dispatch, or unattainable from midnight.
# 3. Bars are means over the ten policies; the dashed line is the offline minimum over all dispatches.
fig,ax=plt.subplots(figsize=(6.5,3.0)); cs=list(NAME)
y=np.arange(len(cs)); left=np.zeros(len(cs))
for k,col,l in (('unprev',GREY,'Unpreventable'),('history',ORG,'Lost through earlier dispatch'),('controllable',RED,'Recoverable at dispatch')):
    v=M.loc[cs,k].values; ax.barh(y,v,left=left,color=col,label=l,height=.68); left+=v
for i,v in enumerate(left): ax.text(v+8,i,f'{v:.0f}',va='center',fontsize=8)
ax.axvline(best,ls='--',lw=.9,color='k'); ax.text(best,-.75,f'offline minimum {best:.0f}',ha='center',fontsize=7)
ax.set_yticks(y,[NAME[c] for c in cs]); ax.invert_yaxis(); ax.set_xlim(0,730); ax.set_xlabel('Voltage-violation time (min/day)')
ax.legend(loc='upper center',bbox_to_anchor=(.45,-.2),ncol=3); save(fig,'fig2_violations',6.6)
# ---- Fig 3 hour labels
# Methods:
# 1. Every violated hour of the 100 held-out days, for the single-step and the full 3 h layer.
# 2. Each hour replayed offline from the same midnight charge with AC checking, and labelled by whether another dispatch avoids it.
L=pd.read_csv(B+'/tables/labels.csv')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.5),sharey=True,gridspec_kw=dict(wspace=.14))
for ax,c in zip(axs,('single','H3RF')):
    q=L[L.config==c].groupby(['t','label']).size().unstack(fill_value=0).reindex(range(6,24),fill_value=0); b=np.zeros(len(q))
    for lab,col,l in (('unpreventable',GREY,'Unpreventable'),('preventable',ORG,'Preventable'),('other',RED,'Displaceable or unresolved')):
        v=q.get('displaceable',0)+q.get('unresolved',0) if lab=='other' else q.get(lab,0)
        v=np.asarray(v)*np.ones(len(q)); ax.bar(q.index,v,bottom=b,color=col,label=l,width=.8); b+=v
    ax.set_title({'single':'Single-step layer','H3RF':'Full 3 h layer'}[c]); ax.set_xlabel('Hour beginning'); ax.set_xticks([6,9,12,15,18,21]); ax.set_ylim(0,104)
axs[0].set_ylabel('Violated days (of 100)'); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.17))
panel_letter(axs[0],'a'); panel_letter(axs[1],'b',dx=-.07); save(fig,'fig3_hours',6.6)
# ---- Fig 4 storage
# Methods:
# 1. Energy at the start of each hour, summed over the four batteries or the four EVs of one representative home set.
# 2. Lines are means over 10 policies x 10 days; bands span the 10th to 90th percentile of the days.
fig,axs=plt.subplots(1,2,figsize=(6.5,2.6),gridspec_kw=dict(wspace=.28))
for c,col in (('none','k'),('single',RED),('H3',LB),('H3RF',BLUE),('H24RF',GRN)):
    rr=runs(c)
    for ax,k,e0 in ((axs[0],'soc_bat',27.0),(axs[1],'soc_ev',40.5)):
        a=np.array([[e0]+list(np.array(r[k]).sum(1)) for r in rr]); ax.plot(range(25),a.mean(0),color=col,lw=1.4,label=NAME[c],ls='--' if c=='none' else '-')
        if c in('single','H3RF') : ax.fill_between(range(25),*np.percentile(a,[10,90],axis=0),color=col,alpha=.13,lw=0)
for ax,t in zip(axs,('Stationary batteries','Electric vehicles')):
    ax.axvspan(17,22,color='#f1ede2',zorder=0); ax.set_title(t); ax.set_xlabel('Hour of day'); ax.set_xticks(range(0,25,6)); ax.margins(x=.02)
axs[0].set_ylabel('Stored energy (kWh)'); axs[0].set_ylim(-1.5,57)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=5,bbox_to_anchor=(.5,-.17)); panel_letter(axs[0],'a'); panel_letter(axs[1],'b'); save(fig,'fig4_storage',6.6)
# ---- Fig 5 horizon sweep
# Methods:
# 1. Full layer with horizons of 3, 6, 12 and 24 h; the horizon-only layer is shown for comparison.
# 2. Points are means over ten policies; thin lines are the single policies with realistic forecasts.
fig,ax=plt.subplots(figsize=(3.5,2.8)); X=np.array([3,6,12,24]); px=np.arange(4)
for s in range(10): ax.plot(px,[S[(S.config==f'H{h}RF')&(S.seed==s)].total.item() for h in X],color=BLUE,alpha=.18,lw=.7)
for suf,col,l,mk in (('','#777777','Horizon only, realistic forecast','s'),('RF',BLUE,'Full, realistic forecast','o'),('RF_pf',GRN,'Full, perfect forecast','^')):
    ax.plot(px,[M.loc[f'H{h}{suf}','total'] for h in X],color=col,marker=mk,ms=4.5,lw=1.4,label=l)
ax.axhline(best,ls='--',lw=.9,color='k',label='Offline minimum'); ax.set_xticks(px,X); ax.set_xlabel('Horizon (h)'); ax.set_ylabel('Violation time (min/day)'); ax.set_ylim(250,585); ax.margins(x=.06)
ax.legend(loc='upper center',bbox_to_anchor=(.45,-.2),ncol=1); save(fig,'fig5_horizon',3.5)
# ---- Fig 6 fairness
# Methods:
# 1. Normalised daily discomfort of the ten households with a discomfort term, averaged over policies and days.
# 2. Flexible-load households ordered by feeder distance, then electric-vehicle households.
Hh=pd.read_csv(B+'/tables/household.csv'); od=['gen_Gen4','gen_Gen5','gen_Gen3','gen_Gen1','gen_Gen2','gen_Gen6','pev_PEV4','pev_PEV3','pev_PEV1','pev_PEV2']
fig,ax=plt.subplots(figsize=(6.5,2.7))
for k,(c,col,mk) in enumerate((('none','k','x'),('single',RED,'o'),('H3R',LB,'s'),('H3RF',BLUE,'D'),('H3RF_skipbad',GRN,'^'))):
    q=Hh[Hh.config==c].set_index('hh').loc[od]; ax.plot(np.arange(10)+(k-2)*.13,q.disc,mk,color=col,ms=5,label={'H3RF_skipbad':'Full, no curtailment in lost hours'}.get(c,NAME.get(c)))
bus=Hh[Hh.config=='single'].set_index('hh').loc[od].bus
ax.set_xticks(range(10),[f"{'Load' if 'gen' in o else 'EV'}\nbus {bus[o]}" for o in od]); ax.set_ylim(0,1.0); ax.set_ylabel('Normalised discomfort'); ax.axvline(5.5,color='#999',lw=.7)
ax.legend(loc='upper center',bbox_to_anchor=(.48,-.2),ncol=3); save(fig,'fig6_discomfort',6.6)
# ---- Fig 1 schematic
fig,ax=plt.subplots(figsize=(6.6,3.3)); ax.set_position([0,0,1,1]); ax.axis('off'); ax.set_xlim(0,132); ax.set_ylim(0,66)
def box(x,y,w,h,t,lines,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.5',fc=fc,ec='#444',lw=.8))
    ax.text(x+w/2,y+h-4.2,t,ha='center',va='center',fontsize=8,weight='bold'); ax.text(x+w/2,y+(h-6)/2,lines,ha='center',va='center',fontsize=7,linespacing=1.3)
def arr(a,b,**k): ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',lw=1,color='#333',shrinkA=0,shrinkB=0,**k))
box(1,37,28,24,'Learned policy','prices and one action\nper household, rolled\nout over H hours','#e8eef6'); box(1,5,28,24,'Forecasts','load and PV; hour t is\nmetered, later hours\nare predicted','#e8eef6')
ax.add_patch(FancyBboxPatch((34,1),66,64,boxstyle='round,pad=0,rounding_size=1.5',fc='#fafafa',ec='#1f5fa8',lw=1)); ax.text(67,61.5,'Look-ahead safety layer',ha='center',va='center',fontsize=9,color='#1f5fa8')
box(36,37,28,20,'Reachable AC test','which hours can\nstill meet the floor?','#f6eedd'); box(36,7,28,20,'Backward reserve','energy wanted at t+H\nfor the later hours','#f6eedd')
box(70,29,28,28,'Ordered program','1 voltage slack\n2 reserve shortfall\n3 weighted distance\nto the policy','#e4f0e9'); box(70,4,28,16,'AC check','first action; biases\nfor every hour','#e4f0e9')
box(105,37,26,24,'Dispatch','first action only;\nthen t becomes t+1','#e8eef6'); box(105,5,26,24,'Plant','batteries, EVs, loads;\ncumulative\ndiscomfort','#e8eef6')
arr((29,48),(36,48)); arr((29,17),(36,17)); arr((64,46),(70,46)); arr((64,18),(70,32)); arr((77,29),(77,20)); arr((82,20),(82,29)); arr((98,14),(105,40),connectionstyle='arc3,rad=0.2'); arr((118,37),(118,29))
ax.text(83.2,24.5,'if it fails',fontsize=7,va='center')
save(fig,'fig1_layer',6.6)
