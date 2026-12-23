"""Post-hoc system audit of frozen policies; no fitting or threshold changes."""
from pathlib import Path
import os,json,hashlib,math
HERE=Path(__file__).resolve().parent
HERE.joinpath('.runtime').mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(HERE/'.runtime/matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

EXT=HERE.parent/'mmlu_extension_20261127'
RUN=EXT/json.loads((EXT/'latest_analysis.json').read_text())['analysis_path']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cols=['model','condition','partition','subject','question_id','correct','monotone_sigmoid','raw','chosen_identity']
pred=pd.read_csv(RUN/'predictions.csv',usecols=cols)
policies=pd.read_csv(RUN/'threshold_results.csv')
rows=[];group_rows=[]
def interval(errors,n):
    if not n:return (None,None)
    z=1.959963984540054;p=errors/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
for model,g in pred[(pred.partition=='test')&(pred.condition=='base_original')].groupby('model'):
    tau=policies[(policies.model==model)&(policies.condition=='base_original')&(policies.method=='monotone_sigmoid')].iloc[0].threshold
    g=g.copy();g['accepted']=g.monotone_sigmoid>=tau
    def summary(f):
        a=f.accepted;c=f.correct.astype(bool)
        tp=int((a&c).sum());fp=int((a&~c).sum());fn=int((~a&c).sum());tn=int((~a&~c).sum());n=len(f)
        lo,hi=interval(fp,tp+fp)
        return dict(n=n,accepted=tp+fp,paused=tn+fn,TP=tp,FP=fp,FN=fn,TN=tn,coverage=(tp+fp)/n,
          quality=tp/(tp+fp) if tp+fp else None,risk=fp/(tp+fp) if tp+fp else None,risk_ci_low=lo,risk_ci_high=hi,
          quality_ci_low=1-hi if hi is not None else None,quality_ci_high=1-lo if lo is not None else None,
          correct_answer_retention=tp/(tp+fn),error_capture=tn/(tn+fp))
    rows.append({'model':model,'threshold':float(tau),**summary(g)})
    for subject,f in g.groupby('subject'):
        group_rows.append({'model':model,'subject':subject,**summary(f)})
global_df=pd.DataFrame(rows);groups=pd.DataFrame(group_rows)
global_df.to_csv(HERE/'policy_confusion.csv',index=False)
groups.to_csv(HERE/'subject_policy_metrics.csv',index=False)
q=pred[(pred.model=='qwen3_vl_8b')&(pred.condition=='base_original')&(pred.partition=='test')].copy()
tau=float(global_df[global_df.model=='qwen3_vl_8b'].iloc[0].threshold)
q['accepted']=q.monotone_sigmoid>=tau
score_rows=[]
for status,f in q.groupby('correct'):
    for score in ['raw','monotone_sigmoid']:
        x=f[score]
        score_rows.append(dict(reference_agreement=int(status),score=score,n=len(f),mean=x.mean(),sample_sd=x.std(ddof=1),q10=x.quantile(.1),median=x.median(),q90=x.quantile(.9)))
pd.DataFrame(score_rows).to_csv(HERE/'score_distributions.csv',index=False)
q[['question_id','subject','chosen_identity','correct','raw','monotone_sigmoid','accepted']].to_csv(HERE/'per_question_audit.csv',index=False)
primary=global_df[global_df.model=='qwen3_vl_8b'].iloc[0]
subject=groups[groups.model=='qwen3_vl_8b'].copy()
assert int(primary.TP)==6779 and int(primary.FP)==530 and int(primary.FN)==3368 and int(primary.TN)==3120
assert int((subject.risk>.1).sum())==13
summary={'date':'2026-12-03','status':'completed post-hoc frozen-policy audit; human outcomes unmeasured',
 'primary_model':'qwen3_vl_8b','positive_decision':'release recommendation','positive_target':'agreement with stored reference',
 'primary_policy':primary.to_dict(),'subject_summary':{'subjects':len(subject),'risk_over_10_percent':int((subject.risk>.1).sum()),
 'min_coverage':subject.coverage.min(),'max_coverage':subject.coverage.max(),'min_risk':subject.risk.min(),'max_risk':subject.risk.max(),
 'mean_subject_quality':subject.quality.mean(),'sample_sd_subject_quality':subject.quality.std(ddof=1)},
 'interval_method':'pointwise two-sided 95% Wilson, descriptive, not simultaneous across subjects',
 'fairness_scope':'subject heterogeneity; no demographic or student fairness outcomes',
 'causal_scope':'offline fixed-answer policy replay; no randomized human A/B outcomes',
 'thresholds_changed':False,'benchmark_labels_changed':False,
 'inputs':{str(p.relative_to(HERE.parent)):sha(p) for p in [RUN/'predictions.csv',RUN/'threshold_results.csv',EXT/'latest_analysis.json']}}
(HERE/'SYSTEM_AUDIT.json').write_text(json.dumps(summary,indent=2)+'\n')

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,3,figsize=(11,3.2))
matrix=np.array([[primary.TP,primary.FP],[primary.FN,primary.TN]],dtype=int)
axs[0].imshow(matrix,cmap='Blues');axs[0].set(xticks=[0,1],xticklabels=['Reference match','Mismatch'],yticks=[0,1],yticklabels=['Release','Pause'],title='Release decision audit')
for (i,j),v in np.ndenumerate(matrix):axs[0].text(j,i,f'{["TP","FP","FN","TN"][i*2+j]}\n{v:,}',ha='center',va='center',color='white' if v>5000 else 'black',fontsize=11)
for status,color,label in [(1,'#28618a','Reference match'),(0,'#bc633a','Mismatch')]:
    axs[1].hist(q[q.correct==status].monotone_sigmoid,bins=np.linspace(0,1,16),alpha=.55,color=color,label=label)
axs[1].axvline(tau,color='black',ls='--',lw=1,label='Frozen threshold')
axs[1].set(xlabel='Calibrated probability',ylabel='Questions',title='Distribution, not only mean');axs[1].legend(fontsize=6)
axs[2].hist(subject.quality,bins=np.linspace(.6,1,17),color='#427f6a',edgecolor='white')
axs[2].axvline(.9,color='#b23c3c',ls='--',lw=1)
axs[2].set(xlabel='Released-answer agreement',ylabel='Subjects',title='57 subject outcomes');axs[2].xaxis.set_major_formatter(PercentFormatter(1))
fig.tight_layout()
for ext in ['svg','png']:fig.savefig(HERE/('system_audit.'+ext),dpi=170,bbox_inches='tight')
plt.close(fig)

worst=subject.sort_values(['risk','accepted'],ascending=[False,False]).head(8).sort_values('risk')
fig,ax=plt.subplots(figsize=(8,3.1))
x=worst.risk.to_numpy();ax.errorbar(x,np.arange(len(worst)),xerr=np.vstack([x-worst.risk_ci_low,worst.risk_ci_high-x]),fmt='o',color='#a54b37',capsize=3)
ax.set_yticks(np.arange(len(worst)),[s.replace('_',' ') for s in worst.subject]);ax.axvline(.1,ls='--',color='grey');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(xlabel='Reference mismatch among released answers (pointwise 95% Wilson CI)',title='Diagnostic subjects selected by highest observed risk')
fig.tight_layout()
for ext in ['svg','png']:fig.savefig(HERE/('subject_risk.'+ext),dpi=170,bbox_inches='tight')
plt.close(fig)
print(json.dumps({'primary':summary['primary_policy'],'subjects':summary['subject_summary']},indent=2))
