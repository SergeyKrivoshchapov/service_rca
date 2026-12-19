#!/usr/bin/env python3
"""Offline RCA figures. Reads CSV only; never trains or modifies input runs."""
import argparse
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--train',type=Path,default=Path('results/rca_ml_v2/train-5_uul_6d'))
p.add_argument('--test',type=Path,default=Path('results/rca_ml_v2/test-6vdslgkz'))
p.add_argument('--out',type=Path,default=Path('results/rca_ml_v2/figures'))
a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':300,'svg.fonttype':'none','axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
BLUE='#35658b'; ORANGE='#c18b45'; GRAY='#9aa5ae'
NAMES={'gat':'GAT','graphsage':'GraphSAGE','graph_transformer':'Graph Transformer','mlp':'MLP','lstm':'LSTM','transformer':'Transformer','diagfusion_otel':'DiagFusion-OTel','max_deviation':'Max-Deviation','random_walk':'Random Walk','slow_calls':'Slow Calls','microrank':'MicroRank'}
NN=['gat','graph_transformer','graphsage','lstm','mlp','transformer']
made=[]; skipped=[]
def read(f):
    d=pd.read_csv(f); d.columns=[re.sub(r'[^a-z0-9]+','_',str(c).lower()).strip('_') for c in d.columns]
    aliases={'method':['model','algorithm'],'profile':['input','features'],'accuracy':['top1','top_1','acc'],'source':['target','root_cause','true_service'],'trial':['incident','case','case_id','incident_id'],'ms':['latency_ms','inference_ms','median_ms','time_ms'],'rank':['mean_rank','place'],'cohort':['fault','fault_type','scenario'],'service':['candidate','candidate_service'],'score':['logit','probability'],'seed':['random_seed'],'epoch':['epochs']}
    for k,opts in aliases.items():
        if k not in d:
            for x in opts:
                if x in d: d=d.rename(columns={x:k}); break
    for k in ['accuracy','ms','rank','score','epoch','train_loss','val_loss','validation_loss']:
        if k in d:
            s=d[k].astype(str); d[k]=pd.to_numeric(s.str.rstrip('%'),errors='coerce');
            if k=='accuracy':
                mask=s.str.endswith('%'); d.loc[mask,k]/=100
                if not mask.any() and d[k].max()>1 and d[k].max()<=100: d[k]/=100
    return d

def require(d,*cols):
    missing=set(cols)-set(d.columns)
    if missing: raise ValueError(f'missing columns {sorted(missing)}; found {list(d.columns)}')
    return d

def load_inc(root,split):
    files=sorted(root.rglob(f'{split}_incidents.csv'))
    if not files: raise ValueError(f'no {split}_incidents.csv under {root}')
    ds=[]
    for f in files:
        d=read(f)
        if 'seed' not in d: d['seed']=f.parent.name
        ds.append(d)
    d=pd.concat(ds,ignore_index=True); require(d,'method','profile','accuracy','trial','seed')
    if d.duplicated(['method','profile','trial','seed']).any(): raise ValueError('duplicate incident rows')
    return d

def save(fig,name):
    for ext in ['png','svg']: fig.savefig(a.out/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig); made.append(name)

def task(name,fn):
    try: fn()
    except (ValueError,KeyError,FileNotFoundError,TypeError) as e:
        plt.close('all'); skipped.append(f'{name}: {e}')

def label(m): return NAMES.get(m,m)
def inc(): return load_inc(a.test,'test')
def ext(d): return d[(d.profile=='extended') & d.method.isin(NN)]
def means(d): return d.groupby(['method','profile']).accuracy.mean()
def comparison():
    s=means(inc()).sort_values(); fig,ax=plt.subplots(figsize=(8,6)); ax.barh([f'{label(m)} · {p}' for m,p in s.index],s*100,color=[BLUE if p=='extended' else ORANGE if p=='red' else GRAY for m,p in s.index]); ax.set(xlabel='Top-1 accuracy (%)',xlim=(0,100)); save(fig,'01_baselines')
def paired():
    s=means(inc()).unstack().reindex(NN); fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(s)); ax.bar(x-.19,s.red*100,.38,label='RED',color=ORANGE); ax.bar(x+.19,s.extended*100,.38,label='Extended',color=BLUE); ax.set_xticks(x,[label(m) for m in s.index],rotation=20,ha='right'); ax.set(ylabel='Accuracy (%)',ylim=(0,100)); ax.legend(frameon=False); save(fig,'02_profiles')
def faults():
    d=ext(inc()); require(d,'cohort'); s=d.groupby(['method','cohort']).accuracy.mean().unstack().reindex(NN); require(s,'outage','delay'); fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(s)); ax.bar(x-.19,s.outage*100,.38,label='Outage',color=BLUE); ax.bar(x+.19,s.delay*100,.38,label='Delay',color=ORANGE); ax.set_xticks(x,[label(m) for m in s.index],rotation=20,ha='right'); ax.set(ylabel='Accuracy (%)',ylim=(0,100)); ax.legend(frameon=False); save(fig,'03_faults')
def services():
    d=ext(inc()); require(d,'source'); s=d.groupby(['source','method']).accuracy.mean().unstack().reindex(columns=NN); fig,ax=plt.subplots(figsize=(7,7)); im=ax.imshow(s*100,vmin=0,vmax=100,cmap='Blues',aspect='auto'); ax.set_xticks(range(len(s.columns)),[label(m) for m in s.columns],rotation=35,ha='right'); ax.set_yticks(range(len(s)),s.index); fig.colorbar(im,ax=ax,label='Accuracy (%)'); ax.grid(False); save(fig,'04_services')
def stability():
    d=ext(inc()); s=d.groupby(['method','seed']).accuracy.mean().unstack().reindex(NN); fig,ax=plt.subplots(figsize=(8,4));
    for i,(_,r) in enumerate(s.iterrows()):
        v=r.dropna().to_numpy()*100; ax.scatter(np.full(len(v),i),v,color=BLUE,s=35); ax.plot([i-.2,i+.2],[v.mean()]*2,color='black')
    ax.set_xticks(range(len(s)),[label(m) for m in s.index],rotation=20,ha='right'); ax.set(ylabel='Accuracy (%)',ylim=(0,100)); save(fig,'05_seeds')
def latency():
    d=inc(); require(d,'ms'); s=d.groupby(['method','profile']).agg(accuracy=('accuracy','mean'),ms=('ms','median')); s=s[s.ms>0]; fig,ax=plt.subplots(figsize=(8,5));
    for (m,p),r in s.iterrows():
        ax.scatter(r.ms,r.accuracy*100,color=BLUE if p=='extended' else ORANGE if p=='red' else GRAY); ax.annotate(label(m)+(' / R' if p=='red' else ''),(r.ms,r.accuracy*100),xytext=(4,4),textcoords='offset points',fontsize=7)
    ax.set(xscale='log',xlabel='Median inference latency (ms)',ylabel='Accuracy (%)',ylim=(0,105)); save(fig,'06_latency')
def generalization():
    v=means(ext(load_inc(a.train,'validation'))); t=means(ext(inc())); s=pd.concat([v.rename('Validation'),t.rename('Test')],axis=1).dropna();
    if s.empty: raise ValueError('no matching validation and test configurations')
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(s)); ax.bar(x-.19,s.Validation*100,.38,color=GRAY,label='Validation'); ax.bar(x+.19,s.Test*100,.38,color=BLUE,label='Test'); ax.set_xticks(x,[label(m) for m,p in s.index],rotation=20,ha='right'); ax.set(ylabel='Accuracy (%)',ylim=(0,100)); ax.legend(frameon=False); save(fig,'07_generalization')
def predictions():
    d=inc(); require(d,'source'); files=sorted(a.test.rglob('test_predictions.csv')); parts=[]
    for f in files:
        q=read(f); require(q,'method','profile','trial','service','score');
        if 'seed' not in q: q['seed']=f.parent.name
        parts.append(q)
    if not parts: raise ValueError('no prediction CSVs')
    q=pd.concat(parts,ignore_index=True); keys=['method','profile','trial','seed']; q=q.drop(columns=['source'],errors='ignore').merge(d[keys+['source']],on=keys,how='inner',validate='many_to_one');
    if q.empty: raise ValueError('prediction IDs do not match incidents')
    return q,keys

def topk():
    q,keys=predictions(); q=ext(q); records=[]
    for key,g in q.groupby(keys):
        if g.service.duplicated().any() or g.score.isna().any(): raise ValueError('invalid candidate scores')
        target=g[g.service==g.source.iloc[0]]; vals=[]
        if target.empty: vals=[0]*5
        else:
            s=target.score.iloc[0]; above=(g.score>s).sum(); tied=(g.score==s).sum(); vals=[np.clip((k-above)/tied,0,1) for k in range(1,6)]
        records.append([key[0],*vals])
    if not records: raise ValueError('no extended predictions')
    s=pd.DataFrame(records,columns=['method',1,2,3,4,5]).groupby('method').mean(); fig,ax=plt.subplots(figsize=(7,4));
    for m,r in s.iterrows(): ax.plot(range(1,6),r*100,marker='o',label=label(m))
    ax.set(xlabel='K',ylabel='Top-K accuracy (%)',xticks=range(1,6),ylim=(0,102)); ax.legend(frameon=False,ncol=2); save(fig,'08_topk')
def confusion():
    q,keys=predictions(); q=q[(q.method=='gat')&(q.profile=='extended')]; names=sorted(q.source.unique()); mat=pd.DataFrame(0.,index=names,columns=names)
    if not names: raise ValueError('no GAT predictions')
    for _,g in q.groupby(keys):
        top=g[g.score==g.score.max()];
        if top.empty or not set(top.service)<=set(names): raise ValueError('invalid or unknown predicted candidate')
        for s in top.service: mat.loc[g.source.iloc[0],s]+=1/len(top)
    mat=mat.div(mat.sum(axis=1),axis=0); fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(len(names)),names,rotation=90); ax.set_yticks(range(len(names)),names); ax.set(xlabel='Predicted service',ylabel='True service'); ax.grid(False); fig.colorbar(im,ax=ax,label='Fraction'); save(fig,'09_confusion_gat')
def learning():
    parts=[]
    for f in a.train.rglob('*.csv'):
        if not any(w in f.name.lower() for w in ['history','epoch','loss','learning']): continue
        d=read(f); d=d.rename(columns={'validation_loss':'val_loss'}) if 'val_loss' not in d else d
        if {'epoch','train_loss','val_loss','method','profile'}<=set(d): parts.append(d)
    if not parts: raise ValueError('no recognized epoch history CSV with method/profile/train_loss/val_loss')
    d=ext(pd.concat(parts));
    if d.empty: raise ValueError('no extended learning histories')
    fig,ax=plt.subplots(figsize=(8,5));
    for m,g in d.groupby('method'):
        s=g.groupby('epoch')[['train_loss','val_loss']].mean(); line,=ax.plot(s.index,s.val_loss,label=label(m)); ax.plot(s.index,s.train_loss,ls='--',color=line.get_color(),alpha=.6)
    ax.set(xlabel='Epoch',ylabel='Loss'); ax.legend(frameon=False,ncol=2,title='Solid: validation · dashed: train'); save(fig,'10_learning')
for name,fn in [('baselines',comparison),('profiles',paired),('faults',faults),('services',services),('seeds',stability),('latency',latency),('generalization',generalization),('topk',topk),('confusion',confusion),('learning',learning)]: task(name,fn)
report='Generated:\n'+'\n'.join(made)+'\nSkipped:\n'+'\n'.join(skipped)+'\n'; (a.out/'report.txt').write_text(report); print(report); print(a.out)
if not made: raise SystemExit(1)
