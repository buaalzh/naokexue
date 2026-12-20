"""Rebuild manuscript figures and source tables from completed experiments."""
from pathlib import Path
import hashlib
import itertools
import json
import shutil
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Polygon

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent if ROOT.name=='code' else ROOT / 'final_paper'
FIG = OUT / 'figures'
DATA = OUT / 'source_data'
QA = OUT / 'qa'
HELPERS = ROOT if ROOT.name == 'code' else OUT / 'code'
sys.path.insert(0, str(HELPERS))
from audit_panel_alignment import require_matplotlib_panel_alignment

for p in (OUT, FIG, DATA, QA):
    p.mkdir(parents=True, exist_ok=True)
sources = {
    'grid_inputs.txt': DATA/'grid_inputs.txt',
    'grid_scores.csv': DATA/'grid_scores.csv',
    'continuous_scores.csv': DATA/'continuous_scores.csv',
    'feedback_scores.csv': DATA/'feedback_scores.csv',
    'training_blocks.csv': DATA/'training_blocks.csv',
    'grid_predictions.csv': DATA/'grid_predictions.csv',
    'component_predictions.csv': DATA/'component_predictions.csv',
    'feedback_predictions.csv': DATA/'feedback_predictions.csv',
    'continuous_predictions.csv': DATA/'continuous_predictions.csv',
    'counter_per_seed.csv': DATA/'counter_per_seed.csv',
    'geometry_per_seed.csv': DATA/'geometry_per_seed.csv',
}
for name, src in sources.items():
    assert src.is_file(), f'Missing packaged source data: {name}'

grid = pd.read_csv(DATA/'grid_scores.csv')
cont = pd.read_csv(DATA/'continuous_scores.csv')
feedback = pd.read_csv(DATA/'feedback_scores.csv')
course = pd.read_csv(DATA/'training_blocks.csv')
ORDER = [0,1,3,4,5]
NAMES = {0:'Reference',1:'Full tonic',3:'Mean only',4:'Centered',5:'Reassigned'}
COLORS = {0:'#40464D',1:'#668CA5',3:'#7C8389',4:'#B45B73',5:'#A28D5E'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':9,
 'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':9,
 'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
 'xtick.major.width':.65,'ytick.major.width':.65,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'savefig.dpi':600,'figure.facecolor':'white','axes.facecolor':'white'})

def stats(x):
    x=np.asarray(x,dtype=float); n=len(x); sd=x.std(ddof=1)
    h=t.ppf(.975,n-1)*sd/np.sqrt(n)
    return dict(n=n,mean=x.mean(),sd=sd,low=x.mean()-h,high=x.mean()+h)

def signflip(x):
    x=np.asarray(x); null=np.array([np.mean(x*np.array(s)) for s in itertools.product([-1,1],repeat=len(x))])
    return float(np.mean(np.abs(null)>=abs(x.mean())-1e-12))

summary=[]
for task, df in [('grid',grid),('continuous',cont)]:
    for mode, group in df.groupby('mode'):
        for metric in ['accuracy','ce']+(['auc','recall0','recall1'] if task=='grid' else []):
            vals=group[metric].to_numpy()*(100 if metric in ['accuracy','recall0','recall1'] else 1)
            summary.append(dict(task=task,condition=NAMES[mode],mode=mode,metric=metric,**stats(vals)))
pd.DataFrame(summary).to_csv(DATA/'aggregate_results.csv',index=False)
contrasts=[]
paired_rows=[]
for task,df in [('grid',grid),('continuous',cont)]:
    for other in sorted(set(df['mode'])-{4}):
        a=df[df['mode']==4].set_index('seed').sort_index()
        b=df[df['mode']==other].set_index('seed').sort_index()
        assert a.index.equals(b.index)
        for metric in ['accuracy','ce']:
            d=(a[metric]-b[metric]).to_numpy()*(100 if metric=='accuracy' else -1)
            paired_rows.extend(dict(task=task,seed=int(seed),comparison=NAMES[other],metric='accuracy_gain_pp' if metric=='accuracy' else 'ce_reduction',value=float(value)) for seed,value in zip(a.index,d))
            contrasts.append(dict(task=task,contrast='Centered - '+NAMES[other],metric='accuracy_gain_pp' if metric=='accuracy' else 'ce_reduction',**stats(d),positive=int((d>0).sum()),p_exact=signflip(d)))
p=feedback.pivot(index='seed',columns=['feedback','mode'],values='ce').sort_index()
live=p['live'][0]-p['live'][4]; free=p['free'][0]-p['free'][4]
interaction=live-free
contrasts.append(dict(task='feedback',contrast='Live benefit - preceding-free benefit',metric='ce_interaction',**stats(interaction),positive=int((interaction>0).sum()),p_exact=signflip(interaction)))
pd.DataFrame(contrasts).to_csv(DATA/'paired_contrasts.csv',index=False)
pd.DataFrame(paired_rows).to_csv(DATA/'paired_contrasts_per_seed.csv',index=False)
pd.DataFrame({'seed':p.index,'live_ce_benefit':live,'free_ce_benefit':free,'interaction':interaction}).to_csv(DATA/'feedback_interaction_per_seed.csv',index=False)


if __name__=='__main__':
    from publication_figures import render_all
    render_all(globals())
    print('Created four figures, provenance, complete seed tables and paired contrasts.')
