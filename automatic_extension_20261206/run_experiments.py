"""CPU-only supplemental experiments on archived MMLU scores, with immutable inputs."""
from pathlib import Path
import os,json,hashlib,datetime,math,sys
HERE=Path(__file__).resolve().parent
HERE.joinpath('.runtime').mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(HERE/'.runtime/matplotlib')
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp,logit
from scipy.optimize import minimize
from scipy.stats import norm,beta
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
import joblib
threadpool_limits(1)

PROJECT=HERE.parent;EXT=PROJECT/'mmlu_extension_20261127'
P=json.loads((HERE/'protocol.json').read_text())
RUN=EXT/json.loads((EXT/'latest_analysis.json').read_text())['analysis_path']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def save(name,value):
    (HERE/name).write_text(json.dumps(clean(value),indent=2)+'\n')
def status(stage,**kw):
    save('STATUS.json',{'stage':stage,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw})
    print(stage,kw,flush=True)

FEATURES=['logit_raw','top_two_margin','log_choice_mass','order_agreement','order_probability_gap']
ONE=FEATURES[:3]
SCALARS={'raw_calibrated':'logit_raw','entropy_calibrated':'entropy_logodds','topgap_calibrated':'top_two_margin','swap_mean_calibrated':'swap_mean_logodds','swap_min_calibrated':'swap_min_logodds','agreement_first_calibrated':'agreement_first_logodds'}
def fit_scalar(x,y):
    x=np.asarray(x);y=np.asarray(y)
    mean=float(x.mean());scale=max(float(x.std()),1e-6);z=(x-mean)/scale
    def fun(ab):
        eta=ab[0]+ab[1]*z;d=expit(eta)-y
        return float(np.mean(np.logaddexp(0,eta)-y*eta)),np.array([d.mean(),np.mean(d*z)])
    result=minimize(fun,[float(logit(np.clip(y.mean(),1e-5,1-1e-5))),1.],jac=True,bounds=[(None,None),(1e-6,None)],method='L-BFGS-B')
    if not result.success:raise RuntimeError(result.message)
    return [float(result.x[0]-result.x[1]*mean/scale),float(result.x[1]/scale)]
def fit_all(cal,model,seed):
    y=cal.correct.to_numpy();fits={}
    for method,col in SCALARS.items():fits[method]=fit_scalar(cal[col],y)
    for method,cols in [('one_query_logistic',ONE),('augmented_logistic',FEATURES)]:
        fits[method]=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=seed)).fit(cal[cols],y)
    depth=FOREST_DEPTH[model]
    fits['shallow_forest']=RandomForestClassifier(n_estimators=160,max_depth=depth,min_samples_leaf=10,max_features=1.,n_jobs=1,random_state=seed).fit(cal[FEATURES],y)
    return fits
def predict(fits,f):
    result={}
    for method,fit in fits.items():
        if method in SCALARS:result[method]=expit(fit[0]+fit[1]*f[SCALARS[method]].to_numpy())
        else:result[method]=fit.predict_proba(f[ONE if method=='one_query_logistic' else FEATURES])[:,1]
    return result
def order_indices(f,s):
    return np.lexsort((f.question_id.to_numpy(),-np.asarray(s)))
def half_mask(f,s):
    a=np.zeros(len(f),dtype=bool);a[order_indices(f,s)[:len(f)//2]]=True;return a
def summarize(y,s,accepted=None):
    y=np.asarray(y);s=np.asarray(s);a=np.ones(len(y),dtype=bool) if accepted is None else np.asarray(accepted)
    n=int(a.sum());e=int((1-y[a]).sum())
    return {'n':len(y),'answered':n,'errors':e,'coverage':n/len(y),'risk':e/n if n else None,'quality':1-e/n if n else None,'Brier':float(np.mean((s-y)**2))}
def wilson(e,n):
    e=np.asarray(e);n=np.asarray(n);z=norm.ppf(.95);p=e/np.maximum(n,1)
    return (p+z*z/(2*np.maximum(n,1))+z*np.sqrt(p*(1-p)/np.maximum(n,1)+z*z/(4*np.maximum(n,1)**2)))/(1+z*z/np.maximum(n,1))
def decide(y,s,target=.1,thresholds=None,rule='wilson_search'):
    y=np.asarray(y);s=np.asarray(s)
    if thresholds is None:
        ix=np.argsort(-s,kind='stable');ss=s[ix];nn=np.flatnonzero(np.r_[ss[1:]!=ss[:-1],True])+1
        th=ss[nn-1];e=np.cumsum(1-y[ix])[nn-1]
    else:
        th=np.unique(thresholds);mask=s[:,None]>=th[None,:];nn=mask.sum(0);e=((1-y)[:,None]*mask).sum(0)
    if rule=='bonferroni_cp':
        upper=np.ones(len(nn));ok=(nn>0)&(e<nn)
        upper[ok]=beta.ppf(1-.05/(3*9*20),e[ok]+1,nn[ok]-e[ok])
    else:upper=wilson(e,nn)
    feasible=(nn>=P['minimum_accepted'])&(upper<=target)
    if not feasible.any():return {'threshold':2.,'decision_answered':0,'decision_errors':0,'decision_bound':None,'decision_coverage':0.}
    indexes=np.flatnonzero(feasible);j=indexes[np.argmax(nn[indexes])]
    return {'threshold':float(th[j]),'decision_answered':int(nn[j]),'decision_errors':int(e[j]),'decision_bound':float(upper[j]),'decision_coverage':float(nn[j]/len(y))}

def load_features():
    old=pd.read_csv(RUN/'predictions.csv')
    old=old[old.condition=='base_original'].copy().sort_values(['model','question_id']).reset_index(drop=True)
    extras=[]
    for source in json.loads((RUN/'inference_sources.json').read_text()):
        rows=[]
        for line in (EXT/source['path']/'scores.jsonl').open():
            r=json.loads(line)
            if r['condition'] not in ['base_original','base_permuted']:continue
            v=np.asarray(r['logits'],dtype=float);prob=np.exp(v-logsumexp(v));mapped=np.zeros(4);mapped[np.asarray(r['option_order'])]=prob
            rows.append((r['question_id'],r['condition'],mapped))
        by={}
        for question,condition,prob in rows:by.setdefault(question,{})[condition]=prob
        f=old[old.model==source['model']]
        for row in f.itertuples():
            pair=by[row.question_id];a=pair['base_original'];b=pair['base_permuted'];chosen=int(row.chosen_identity)
            assert chosen==int(a.argmax())
            mean=(a+b)/2;entropy=-float(np.sum(a*np.log(np.maximum(a,1e-300))))/np.log(4)
            item={'model':row.model,'question_id':row.question_id,'entropy_score':1-entropy,'swap_mean':float(mean[chosen]),'swap_min':float(min(a[chosen],b[chosen])),'agreement_first':.5*row.order_agreement+.5*row.raw,'ensemble_chosen':int(mean.argmax()),'ensemble_confidence':float(mean.max())}
            for j in range(4):item['original_p'+str(j)]=float(a[j]);item['peer_p'+str(j)]=float(b[j])
            extras.append(item)
        status('mapped scores',model=source['model'],questions=len(f))
    extra=pd.DataFrame(extras)
    out=old.merge(extra,on=['model','question_id'],validate='one_to_one')
    for source,target in [('entropy_score','entropy_logodds'),('swap_mean','swap_mean_logodds'),('swap_min','swap_min_logodds'),('agreement_first','agreement_first_logodds')]:out[target]=logit(np.clip(out[source],1e-12,1-1e-12))
    qs=pd.read_json(EXT/'data/derived/questions.jsonl',lines=True)
    out=out.merge(qs[['question_id','answer']],on='question_id',validate='many_to_one')
    out['ensemble_correct']=(out.ensemble_chosen==out.answer).astype(int)
    out.to_csv(HERE/'derived_features.csv.gz',index=False,compression='gzip')
    return out

def bootstrap_comparisons(test,scores,model):
    methods=list(scores);y=test.correct.to_numpy();accept=np.stack([half_mask(test,scores[m]) for m in methods],axis=1).astype(float)
    error=accept*(1-y)[:,None];n=len(y);rng=np.random.default_rng(P['bootstrap_seed']);samples=[]
    for start in range(0,P['bootstrap_repetitions'],50):
        weights=rng.multinomial(n,np.full(n,1/n),size=min(50,P['bootstrap_repetitions']-start))
        samples.append((weights@error)/(weights@accept))
    risks=np.concatenate(samples);baseline=methods.index('raw_calibrated');rows=[]
    for j,m in enumerate(methods):
        delta=risks[:,baseline]-risks[:,j];lo,hi=np.quantile(delta,[.025,.975])
        point=float(error[:,baseline].sum()/accept[:,baseline].sum()-error[:,j].sum()/accept[:,j].sum())
        rows.append(dict(model=model,method=m,reference='raw_calibrated',point_gain=point,lower=lo,upper=hi,repetitions=len(delta)))
    return rows

def main():
    if (HERE/'COMPLETED.json').exists():raise RuntimeError('Completed run exists; preserve it before creating a new dated extension.')
    status('validating immutable inputs')
    for rel,h in P['inputs'].items():assert sha(PROJECT/rel)==h,rel
    save('RUN_LOCK.json',{'protocol_sha256':sha(HERE/'protocol.json'),'script_sha256':sha(Path(__file__)),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'test_previously_examined':True})
    status('loading archived probabilities')
    data=load_features();canonical_rows=[];policy_rows=[];ensemble_rows=[];bootstrap_rows=[];cost_rows=[];fits_log={};canonical={};allpred=[]
    for model,g in data.groupby('model',sort=False):
        cal=g[g.partition=='calibration'].copy();dec=g[g.partition=='decision'].copy();test=g[g.partition=='test'].copy()
        assert len(cal)==len(dec)==743 and len(test)==13797
        fits=fit_all(cal,model,20261117)
        # Restore the original trained comparators, rather than silently refitting them.
        original=json.loads((RUN/'fitted_scores.json').read_text())[model]
        fits['raw_calibrated']=original['sigmoid']
        for method,file in [('one_query_logistic','ablation_no_stability'),('augmented_logistic','augmented_logistic'),('shallow_forest','shallow_forest')]:fits[method]=joblib.load(RUN/'models'/f'{model}_{file}.joblib')
        pc=predict(fits,cal);pd_=predict(fits,dec);pt=predict(fits,test);canonical[model]=(fits,pc,pd_,pt)
        for method in P['methods']:
            row={'model':model,'method':method,'queries':P['query_counts'][method],**summarize(test.correct,pt[method],half_mask(test,pt[method]))};canonical_rows.append(row)
            for target in P['target_risks']:
                for rule in ['wilson_search','wilson_grid','bonferroni_cp']:
                    grid=None if rule=='wilson_search' else np.quantile(pc[method],P['finite_grid_quantiles'])
                    policy=decide(dec.correct,pd_[method],target,grid,rule)
                    policy_rows.append({'model':model,'method':method,'target':target,'rule':rule,**policy,**summarize(test.correct,pt[method],pt[method]>=policy['threshold'])})
            saved=test[['question_id','subject','partition','model','correct']].copy();saved['method']=method;saved['score']=pt[method];saved['top_half']=half_mask(test,pt[method]);allpred.append(saved)
        # Probability averaging changes the selected answer, so report this separate arm explicitly.
        fit=fit_scalar(logit(np.clip(cal.ensemble_confidence,1e-12,1-1e-12)),cal.ensemble_correct)
        se=expit(fit[0]+fit[1]*logit(np.clip(test.ensemble_confidence,1e-12,1-1e-12)))
        ensemble_rows.append({'model':model,'task':'changed answer: argmax mean mapped probabilities','all_answer_accuracy':float(test.ensemble_correct.mean()),'original_accuracy':float(test.correct.mean()),'changed_answers':int((test.ensemble_chosen!=test.chosen_identity).sum()),'changed_from_wrong_to_right':int(((test.correct==0)&(test.ensemble_correct==1)).sum()),'changed_from_right_to_wrong':int(((test.correct==1)&(test.ensemble_correct==0)).sum()),**summarize(test.ensemble_correct,se,half_mask(test,se))})
        bootstrap_rows.extend(bootstrap_comparisons(test,pt,model))
        fits_log[model]={m:v for m,v in fits.items() if m in SCALARS}
        joblib.dump(fits,HERE/f'{model}_fitted_scores.joblib')
        status('canonical comparators completed',model=model)
    pd.DataFrame(canonical_rows).to_csv(HERE/'canonical_comparators.csv',index=False)
    pd.DataFrame(policy_rows).to_csv(HERE/'threshold_sensitivity.csv',index=False)
    pd.DataFrame(ensemble_rows).to_csv(HERE/'answer_ensemble_separate.csv',index=False)
    pd.DataFrame(bootstrap_rows).to_csv(HERE/'paired_fixed_selection_intervals.csv',index=False)
    pd.concat(allpred).to_csv(HERE/'canonical_test_predictions.csv.gz',index=False,compression='gzip')
    save('scalar_calibration_parameters.json',fits_log)
    for model in P['models']:
        rows=[r for r in canonical_rows if r['model']==model];base=next(r for r in rows if r['method']=='raw_calibrated')
        for row in rows:
            delta=base['errors']-row['errors'];extra=13797*(row['queries']-1)
            cost_rows.append({'model':model,'method':row['method'],'extra_queries':extra,'fewer_reference_disagreements':delta,'additional_queries_per_avoided_disagreement':extra/delta if delta>0 else None,'break_even_extra_query_cost_relative_to_one_disagreement':delta/extra if extra else None})
    pd.DataFrame(cost_rows).to_csv(HERE/'query_cost.csv',index=False)

    # Twenty new allocations of the same official validation pool; labels never choose allocations.
    split_rows=[];allocations=[]
    for model,g in data.groupby('model',sort=False):
        test=g[g.partition=='test'].copy();pool=g[g.partition!='test'].copy();origcal=g[g.partition=='calibration']
        counts=origcal.groupby('subject').size().to_dict()
        for seed in P['repartition_seeds']:
            rng=np.random.default_rng(seed);calids=[]
            for subject,part in pool.sort_values('question_id').groupby('subject',sort=True):calids.extend(rng.permutation(part.question_id.to_numpy())[:counts[subject]])
            cal=pool[pool.question_id.isin(calids)].copy();dec=pool[~pool.question_id.isin(calids)].copy()
            assert len(cal)==len(dec)==743 and not set(cal.question_group)&set(dec.question_group)
            if model==P['models'][0]:allocations.extend({'seed':seed,'question_id':x,'role':'calibration' if x in set(calids) else 'decision'} for x in pool.question_id)
            fitted=fit_all(cal,model,seed);dscore=predict(fitted,dec);tscore=predict(fitted,test)
            for method in P['methods']:
                rule=decide(dec.correct,dscore[method]);perf=summarize(test.correct,tscore[method],tscore[method]>=rule['threshold'])
                half=summarize(test.correct,tscore[method],half_mask(test,tscore[method]))
                split_rows.append({'model':model,'seed':seed,'method':method,**perf,'half_risk':half['risk'],'half_errors':half['errors'],'threshold':rule['threshold'],'decision_answered':rule['decision_answered'],'calibration_id_sha256':hashlib.sha256('\n'.join(sorted(calids)).encode()).hexdigest()})
            status('repartition completed',model=model,seed=seed)
    pd.DataFrame(split_rows).to_csv(HERE/'repartition_metrics.csv',index=False)
    pd.DataFrame(allocations).to_csv(HERE/'repartition_allocations.csv',index=False)
    split=pd.DataFrame(split_rows)
    grouped=[]
    for (model,method),g in split.groupby(['model','method']):
        grouped.append({'model':model,'method':method,'runs':len(g),'half_risk_mean':g.half_risk.mean(),'half_risk_sd':g.half_risk.std(ddof=1),'half_risk_min':g.half_risk.min(),'half_risk_max':g.half_risk.max(),'Brier_mean':g.Brier.mean(),'Brier_sd':g.Brier.std(ddof=1),'policy_coverage_mean':g.coverage.mean(),'policy_coverage_min':g.coverage.min(),'policy_coverage_max':g.coverage.max(),'policy_risk_mean':g.risk.mean(),'policy_risk_min':g.risk.min(),'policy_risk_max':g.risk.max(),'runs_over_target':int((g.risk>.1).sum()),'zero_coverage_runs':int((g.answered==0).sum())})
    pd.DataFrame(grouped).to_csv(HERE/'repartition_summary.csv',index=False)

    # Evaluate every subject without that subject in reliability fitting or threshold choice.
    domain=[]
    for model,g in data.groupby('model',sort=False):
        original_cal=g[g.partition=='calibration'];original_dec=g[g.partition=='decision'];alltest=g[g.partition=='test'];subjects=sorted(alltest.subject.unique())
        for subject in subjects:
            cal=original_cal[original_cal.subject!=subject];dec=original_dec[original_dec.subject!=subject];test=alltest[alltest.subject==subject].copy()
            fitted={m:None for m in P['held_out_subject_methods']}
            for method in fitted:
                if method in SCALARS:fitted[method]=fit_scalar(cal[SCALARS[method]],cal.correct)
                else:fitted[method]=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=20261117)).fit(cal[ONE if method=='one_query_logistic' else FEATURES],cal.correct)
            new_d=predict(fitted,dec);new_t=predict(fitted,test)
            orig_fits=canonical[model][0];old_t=predict({m:orig_fits[m] for m in fitted},test)
            for method in fitted:
                policy=decide(dec.correct,new_d[method]);half=summarize(test.correct,new_t[method],half_mask(test,new_t[method]));oldhalf=summarize(test.correct,old_t[method],half_mask(test,old_t[method]))
                domain.append({'model':model,'held_out_subject':subject,'method':method,'calibration_n':len(cal),'decision_n':len(dec),'subject_seen_in_fit':False,'subject_seen_in_threshold_selection':False,**summarize(test.correct,new_t[method],new_t[method]>=policy['threshold']),'half_errors':half['errors'],'half_answered':half['answered'],'original_fit_half_errors':oldhalf['errors'],'threshold':policy['threshold']})
        status('all held-out subjects completed',model=model,subjects=len(subjects))
    pd.DataFrame(domain).to_csv(HERE/'held_out_subject_metrics.csv',index=False)
    domain_agg=[]
    for (model,method),g in pd.DataFrame(domain).groupby(['model','method']):
        n=int(g.n.sum());ans=int(g.answered.sum());err=int(g.errors.sum());ha=int(g.half_answered.sum())
        domain_agg.append({'model':model,'method':method,'subjects':len(g),'n':n,'coverage':ans/n,'policy_risk':err/ans if ans else None,'zero_coverage_subjects':int((g.answered==0).sum()),'subject_half_coverage':ha/n,'held_out_fit_half_risk':g.half_errors.sum()/ha,'original_fit_half_risk':g.original_fit_half_errors.sum()/ha,'subject_macro_risk':g.risk.mean()})
    pd.DataFrame(domain_agg).to_csv(HERE/'held_out_subject_summary.csv',index=False)
    save('SUMMARY.json',{'date':'2026-12-06','status':'automatic experiments completed; human outcomes unmeasured','methods':P['methods'],'primary_comparators':[r for r in canonical_rows if r['model']==P['primary_model']],'primary_repartitions':[r for r in grouped if r['model']==P['primary_model']],'primary_held_out_subjects':[r for r in domain_agg if r['model']==P['primary_model']],'raw_scores_reused':183396,'new_gpu_inference_calls':0,'repartition_fits':3*20*9,'held_out_subject_fits':3*57*4,'finite_grid_candidate_budget':3*9*20,'original_inputs_preserved':True,'post_hoc':True})
    for rel,h in P['inputs'].items():assert sha(PROJECT/rel)==h,rel
    save('requirements-lock.txt.json',{'pip_freeze':os.popen(sys.executable+' -m pip freeze').read().splitlines()})
    save('COMPLETED.json',{'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'protocol.json'),'summary_sha256':sha(HERE/'SUMMARY.json')})
    status('completed',repartition_rows=len(split_rows),held_out_subject_rows=len(domain))

if __name__=='__main__':
    FOREST_DEPTH={}
    for model in P['models']:
        FOREST_DEPTH[model]=joblib.load(RUN/'models'/f'{model}_shallow_forest.joblib').get_params()['max_depth']
    main()
