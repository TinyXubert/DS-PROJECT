"""Fit MMLU correctness scores on calibration only; freeze decisions, then evaluate."""
from pathlib import Path
import datetime,hashlib,inspect,json,math,subprocess,sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp,expit
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold,StratifiedShuffleSplit
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
threadpool_limits(1)
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,float) and not math.isfinite(x):return None
 return x

def save(p,x):p.write_text(json.dumps(clean(x),indent=2)+'\n')
def load_scores(p):
 frames=[];sources=[]
 for name in p['models']:
  candidates=[]
  for f in (HERE/'inference').glob(name+'_*/completed.json'):
   meta=json.loads(f.read_text())
   if not meta['pilot'] and meta['protocol_sha256']==sha(HERE/'protocol.json'):candidates.append((f,meta))
  assert candidates, 'No completed full inference for '+name
  f,meta=sorted(candidates,key=lambda x:x[0].parent.name)[-1];path=f.parent/'scores.jsonl'
  assert sha(path)==meta['scores_sha256'] and meta['questions_sha256']==sha(HERE/'data/derived/questions.jsonl')
  records=[json.loads(line) for line in path.open()];frame=pd.DataFrame(records)
  assert not frame.duplicated(['question_id','condition']).any();assert len(frame)==meta['records']
  frames.append(frame);sources.append({'path':str(f.parent.relative_to(HERE)),**meta})
 return pd.concat(frames,ignore_index=True),sources

def feature_frame(scores):
 frames=[]
 for (model,prefix),g in scores.assign(prefix=scores.condition.str.split('_').str[0]).groupby(['model','prefix']):
  for direction,other in [('original','permuted'),('permuted','original')]:
   f=g[g.condition==prefix+'_'+direction].copy().set_index('question_id');peer=g[g.condition==prefix+'_'+other].set_index('question_id').loc[f.index]
   logits=np.stack(f.logits).astype(np.float64);z=logsumexp(logits,axis=1);pr=np.exp(logits-z[:,None]);chosen=logits.argmax(1)
   assert np.all(chosen==f.chosen_slot.to_numpy())
   rest=logits.copy();rest[np.arange(len(f)),chosen]=-np.inf
   f['logit_raw']=logits[np.arange(len(f)),chosen]-logsumexp(rest,axis=1);f['raw']=expit(f.logit_raw)
   f['top_two_margin']=np.sort(logits,axis=1)[:,-1]-np.sort(logits,axis=1)[:,-2]
   f['log_choice_mass']=z-f.full_vocab_log_normalizer.to_numpy()
   assert np.allclose(np.exp(f.log_choice_mass),f.choice_mass,atol=3e-6)
   assert np.allclose(pr,np.stack(f.conditional_probabilities),atol=3e-7)
   f['order_agreement']=(f.chosen_identity.to_numpy()==peer.chosen_identity.to_numpy()).astype(float)
   peer_logits=np.stack(peer.logits).astype(np.float64);peer_pr=np.exp(peer_logits-logsumexp(peer_logits,axis=1)[:,None])
   slots=np.array([order.index(identity) for order,identity in zip(peer.option_order,f.chosen_identity)])
   f['order_probability_gap']=abs(pr[np.arange(len(f)),chosen]-peer_pr[np.arange(len(f)),slots])
   frames.append(f.reset_index())
 return pd.concat(frames,ignore_index=True)

def estimator(name,p):
 if name.startswith('logistic_C'):return make_pipeline(StandardScaler(),LogisticRegression(C=float(name.split('_C')[1]),max_iter=3000,random_state=p['seed']))
 return RandomForestClassifier(max_depth=int(name[-1]),random_state=p['seed'],**p['forest'])
def metrics(y,prob):
 y=np.asarray(y);prob=np.asarray(prob);which=np.minimum((prob*10).astype(int),9)
 return {'n':len(y),'accuracy':float(y.mean()),'Brier':float(np.mean((prob-y)**2)),'ECE_10':float(sum(np.mean(which==b)*abs(y[which==b].mean()-prob[which==b].mean()) for b in range(10) if np.any(which==b))),'mean_confidence':float(prob.mean())}
def selected_risk(f,method,coverage):
 k=max(1,int(np.floor(coverage*len(f))));tie=f.logit_raw.to_numpy() if method in ['raw','monotone_sigmoid'] else np.zeros(len(f))
 order=np.lexsort((f.question_id.to_numpy(),-tie,-f[method].to_numpy()));chosen=order[:k]
 return {'answered':k,'coverage':k/len(f),'errors':int((1-f.correct.to_numpy()[chosen]).sum()),'risk':float(1-f.correct.to_numpy()[chosen].mean())}
def upper(errors,n):
 if not n:return np.nan
 prob=errors/n;z=norm.ppf(.95);return float((prob+z*z/(2*n)+z*np.sqrt(prob*(1-prob)/n+z*z/(4*n*n)))/(1+z*z/n))
def choose_threshold(f,method,p):
 best={'threshold':1.000001,'decision_answered':0,'decision_errors':0,'decision_coverage':0.,'decision_risk':None,'pointwise_upper':None,'status':'no feasible threshold; pause all'}
 for threshold in np.unique(f[method]):
  kept=f[method]>=threshold;n=int(kept.sum());e=int((1-f.loc[kept,'correct']).sum());bound=upper(e,n)
  if n>=p['minimum_policy_answers'] and bound<=p['policy_target_error'] and n>best['decision_answered']:best={'threshold':float(threshold),'decision_answered':n,'decision_errors':e,'decision_coverage':n/len(f),'decision_risk':e/n,'pointwise_upper':bound,'status':'threshold frozen from decision partition'}
 return best

def main():
 p=json.loads((HERE/'protocol.json').read_text());frozen=json.loads((HERE/'data/derived/frozen.json').read_text());assert frozen['protocol_sha256']==sha(HERE/'protocol.json')
 scores,sources=load_scores(p);f=feature_frame(scores);qs=pd.read_json(HERE/'data/derived/questions.jsonl',lines=True)
 expected=set(qs[qs.partition!='pipeline_check'].question_id)
 for (_,condition),g in f.groupby(['model','condition']):assert set(g.question_id)==expected
 out=HERE/'analysis'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);(out/'figures').mkdir();(out/'models').mkdir();(out/'source_snapshot').mkdir()
 for file in ['analyze.py','infer.py','prepare_data.py','protocol.json']: (out/'source_snapshot'/file).write_bytes((HERE/file).read_bytes())
 save(out/'inference_sources.json',sources);(out/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
 predictions=[];cvrows=[];ablrows=[];learning=[];fits={};policies={};foldrecords=[]
 # Freeze every model and threshold before reporting test metrics.
 for model,g in f.groupby('model'):
  cal=g[(g.partition=='calibration')&(g.condition=='base_original')].copy().reset_index(drop=True);decision=g[(g.partition=='decision')&(g.condition=='base_original')].copy()
  assert not set(cal.question_group)&set(g[g.partition=='test'].question_group)
  x=cal.logit_raw.to_numpy();y=cal.correct.to_numpy()
  fun=lambda ab:float(np.mean(np.logaddexp(0,ab[0]+ab[1]*x)-y*(ab[0]+ab[1]*x)))
  result=minimize(fun,[0,1],bounds=[(None,None),(1e-6,None)],method='L-BFGS-B');assert result.success,result.message
  full=g.copy();full['monotone_sigmoid']=expit(result.x[0]+result.x[1]*full.logit_raw);full['constant_prior']=y.mean()
  folds=list(StratifiedGroupKFold(p['cv_folds'],shuffle=True,random_state=p['seed']).split(cal[p['features']],y,cal.question_group))
  for fold,(tr,va) in enumerate(folds):
   assert not set(cal.iloc[tr].question_group)&set(cal.iloc[va].question_group)
   for role,ix in [('train',tr),('validation',va)]:foldrecords.extend({'model':model,'fold':fold,'role':role,'question_id':cal.iloc[j].question_id} for j in ix)
   for candidate in p['learned_candidates']:
    learner=estimator(candidate,p).fit(cal.iloc[tr][p['features']],y[tr]);prob=learner.predict_proba(cal.iloc[va][p['features']])[:,1];cvrows.append({'model':model,'fold':fold,'candidate':candidate,**metrics(y[va],prob)})
   for name,cols in p['ablation_features'].items():
    learner=estimator('logistic_C1',p).fit(cal.iloc[tr][cols],y[tr]);ablrows.append({'model':model,'fold':fold,'features':name,**metrics(y[va],learner.predict_proba(cal.iloc[va][cols])[:,1])})
   for fraction in p['learning_fractions']:
    for repeat in range(p['learning_repeats']):
     subset=tr
     if fraction<1:
      ix,_=next(StratifiedShuffleSplit(1,train_size=max(8,int(len(tr)*fraction)),random_state=p['seed']+100*fold+repeat).split(tr,y[tr]));subset=tr[ix]
     learner=estimator('logistic_C1',p).fit(cal.iloc[subset][p['features']],y[subset]);learning.append({'model':model,'fold':fold,'fraction':fraction,'repeat':repeat,'training_n':len(subset),**metrics(y[va],learner.predict_proba(cal.iloc[va][p['features']])[:,1])})
  means=pd.DataFrame([r for r in cvrows if r['model']==model]).groupby('candidate').Brier.mean()
  selected=min(p['learned_candidates'],key=lambda c:(means[c],p['learned_candidates'].index(c)))
  forest=min(['forest_depth2','forest_depth3'],key=lambda c:(means[c],c))
  for method,candidate in [('augmented_logistic','logistic_C1'),('cv_selected',selected),('shallow_forest',forest)]:
   learner=estimator(candidate,p).fit(cal[p['features']],y);full[method]=learner.predict_proba(full[p['features']])[:,1];joblib.dump(learner,out/'models'/f'{model}_{method}.joblib')
  for name,cols in p['ablation_features'].items():
   learner=estimator('logistic_C1',p).fit(cal[cols],y);full['ablation_'+name]=learner.predict_proba(full[cols])[:,1];joblib.dump(learner,out/'models'/f'{model}_ablation_{name}.joblib')
  fits[model]={'sigmoid':result.x.tolist(),'constant_prior':float(y.mean()),'fit_ids':cal.question_id.tolist(),'cv_selected':selected,'cv_mean_Brier':means.to_dict()}
  decisions=full[(full.partition=='decision')&(full.condition=='base_original')]
  methods=['raw','monotone_sigmoid','constant_prior','augmented_logistic','cv_selected','shallow_forest']
  policies[model]={method:choose_threshold(decisions,method,p) for method in methods}
  predictions.append(full);print('FITTED',model,'calibration',len(cal),'decision',len(decision),flush=True)
 save(out/'fitted_scores.json',fits);save(out/'frozen_thresholds.json',policies)
 pred=pd.concat(predictions,ignore_index=True);pred.drop(columns=['rendered_prompt','logits','conditional_probabilities','option_order']).to_csv(out/'predictions.csv',index=False)
 metricrows=[];riskrows=[];thresholdrows=[];subjectrows=[];reliability=[]
 for (model,condition),g in pred[pred.partition=='test'].groupby(['model','condition']):
  for method in methods+['ablation_'+n for n in p['ablation_features']]:
   metricrows.append({'model':model,'condition':condition,'method':method,**metrics(g.correct,g[method])})
   for subject,sub in g.groupby('subject'):subjectrows.append({'model':model,'condition':condition,'method':method,'subject':subject,**metrics(sub.correct,sub[method])})
   if method!='constant_prior':
    for coverage in p['coverage_grid']:riskrows.append({'model':model,'condition':condition,'method':method,'requested_coverage':coverage,'random_expected_risk':float(1-g.correct.mean()),**selected_risk(g,method,coverage)})
   if method in methods:
    threshold=policies[model][method]['threshold'];accepted=g[method]>=threshold;n=int(accepted.sum());e=int((1-g.loc[accepted,'correct']).sum())
    thresholdrows.append({'model':model,'condition':condition,'method':method,'threshold':threshold,'n':len(g),'answered':n,'errors':e,'coverage':n/len(g),'risk':e/n if n else None,'pointwise_upper':upper(e,n)})
    for b in range(10):
     mask=(np.minimum((g[method]*10).astype(int),9)==b)
     if mask.any():reliability.append({'model':model,'condition':condition,'method':method,'bin':b,'n':int(mask.sum()),'mean_probability':g.loc[mask,method].mean(),'accuracy':g.loc[mask,'correct'].mean()})
 metricsdf=pd.DataFrame(metricrows);riskdf=pd.DataFrame(riskrows);subdf=pd.DataFrame(subjectrows)
 for name,rows in [('probability_metrics',metricrows),('risk_coverage',riskrows),('threshold_results',thresholdrows),('subject_metrics',subjectrows),('reliability',reliability),('cv_metrics',cvrows),('cv_folds',foldrecords),('ablation_cv',ablrows),('learning_curves',learning)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
 subdf.groupby(['model','condition','method'])[['accuracy','Brier']].mean().rename(columns={'accuracy':'subject_macro_accuracy','Brier':'subject_macro_Brier'}).to_csv(out/'subject_macro_metrics.csv')
 intervals=[];rng=np.random.default_rng(p['seed']+200)
 for model,g in pred[(pred.partition=='test')&(pred.condition=='base_original')].groupby('model'):
  g=g.sort_values('question_id').reset_index(drop=True);reps=[]
  for replicate in range(p['bootstrap_repetitions']):
   sample=g.iloc[rng.integers(0,len(g),len(g))];raw=selected_risk(sample,'raw',.5)['risk'];aug=selected_risk(sample,'augmented_logistic',.5)['risk']
   reps.append({'raw_reduction_vs_random':1-sample.correct.mean()-raw,'augmented_risk_reduction_vs_sigmoid':raw-aug,'augmented_Brier_reduction_vs_sigmoid':np.mean((sample.monotone_sigmoid-sample.correct)**2)-np.mean((sample.augmented_logistic-sample.correct)**2)})
  for name,values in pd.DataFrame(reps).items():
   lo,hi=np.quantile(values,[.025,.975]);intervals.append({'model':model,'comparison':name,'bootstrap_mean':values.mean(),'lower':lo,'upper':hi,'repetitions':len(values)})
 pd.DataFrame(intervals).to_csv(out/'paired_intervals.csv',index=False)
 fig,axs=plt.subplots(1,3,figsize=(13,3.7))
 for ax,model in zip(axs,p['models']):
  g=riskdf[(riskdf.model==model)&(riskdf.condition=='base_original')]
  for method in ['raw','monotone_sigmoid','augmented_logistic','shallow_forest']:
   sub=g[g.method==method];ax.plot(sub.coverage,sub.risk,'o-',label=method)
  ax.axhline(g.random_expected_risk.iloc[0],ls='--',color='grey',label='random selection');ax.set(title=model,xlabel='Coverage',ylabel='Answered error');ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(out/'figures/risk_coverage.png',dpi=150);plt.close(fig)
 rel=pd.DataFrame(reliability);fig,axs=plt.subplots(1,3,figsize=(13,3.7))
 for ax,model in zip(axs,p['models']):
  for method in ['raw','monotone_sigmoid','augmented_logistic']:
   sub=rel[(rel.model==model)&(rel.condition=='base_original')&(rel.method==method)];ax.plot(sub.mean_probability,sub.accuracy,'o-',label=method)
  ax.plot([0,1],[0,1],'--',color='grey');ax.set(title=model,xlabel='Estimated correctness',ylabel='Observed accuracy');ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(out/'figures/reliability.png',dpi=150);plt.close(fig)
 primary=pred[(pred.model==p['primary_model'])&(pred.partition=='test')&(pred.condition=='base_original')]
 cases=primary[primary.correct==0].sort_values('raw',ascending=False).head(5).merge(qs[['question_id','question','choices','answer']],on='question_id')
 cases[['question_id','subject','question','choices','answer','chosen_identity','raw','monotone_sigmoid','augmented_logistic','order_agreement']].to_json(out/'five_error_cases.json',orient='records',indent=2,force_ascii=False)
 pd.DataFrame({'question_id':cases.question_id,'reviewer_1':['']*len(cases),'reviewer_2':['']*len(cases),'reference_source':['']*len(cases),'failure_explanation':['']*len(cases),'disagreement':['']*len(cases),'status':['pending human review']*len(cases)}).to_csv(out/'human_review_template.csv',index=False)
 summary={'status':'completed automatic MMLU analysis; human source review pending','dataset_revision':p['dataset_revision'],'clean_counts':frozen['counts'],'models':p['models'],'score_records':len(scores),'primary_model':p['primary_model'],'base_original_probability_metrics':metricsdf[(metricsdf.condition=='base_original')&metricsdf.method.isin(methods)].to_dict('records'),'base_original_risk_at_half':riskdf[(riskdf.condition=='base_original')&(riskdf.requested_coverage==.5)&riskdf.method.isin(methods)].to_dict('records'),'threshold_results_base_original':[r for r in thresholdrows if r['condition']=='base_original'],'paired_intervals':intervals,'protocol_sha256':sha(HERE/'protocol.json'),'questions_sha256':sha(HERE/'data/derived/questions.jsonl'),'source_sha256':sha(__file__),'no_test_label_tuning':True,'human_review_complete':False}
 save(out/'summary.json',summary);save(out/'completed.json',{'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'summary_sha256':sha(out/'summary.json')});save(HERE/'latest_analysis.json',{'analysis_path':str(out.relative_to(HERE)),'summary_sha256':sha(out/'summary.json')});print('COMPLETED',out,flush=True)
if __name__=='__main__':main()
