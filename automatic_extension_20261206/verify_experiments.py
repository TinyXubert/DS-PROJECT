"""Independent checks for supplemental counts, allocations, bounds and frozen inputs."""
from pathlib import Path
import json,hashlib,math
import pandas as pd
import numpy as np
from scipy.stats import binomtest,beta
from scipy.special import expit
import joblib
import run_experiments as experiment

# Preserve serialized threshold boundaries exactly when replaying >= decisions.
read_csv = lambda *args, **kwargs: pd.read_csv(*args, float_precision="round_trip", **kwargs)

H=Path(__file__).resolve().parent;PROJECT=H.parent;EXT=PROJECT/'mmlu_extension_20261127'
P=json.loads((H/'protocol.json').read_text());done=json.loads((H/'COMPLETED.json').read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(H/'run_experiments.py')==done['script_sha256']==json.loads((H/'RUN_LOCK.json').read_text())['script_sha256']
assert sha(H/'protocol.json')==done['protocol_sha256']
for name,digest in P['inputs'].items():assert sha(PROJECT/name)==digest,name
run=EXT/json.loads((EXT/'latest_analysis.json').read_text())['analysis_path']
f=read_csv(H/'derived_features.csv.gz');canon=read_csv(H/'canonical_comparators.csv')
pred=read_csv(H/'canonical_test_predictions.csv.gz')
orig=read_csv(run/'probability_metrics.csv');origrisk=read_csv(run/'risk_coverage.csv')
threshold=read_csv(H/'threshold_sensitivity.csv')
scalar=json.loads((H/'scalar_calibration_parameters.json').read_text())
canonical_checked=0;bound_checked=0
for model,g in f.groupby('model'):
    assert g.question_id.is_unique and len(g)==15283
    assert np.allclose(g[['original_p0','original_p1','original_p2','original_p3']].sum(axis=1),1,atol=1e-12)
    assert np.allclose(g[['peer_p0','peer_p1','peer_p2','peer_p3']].sum(axis=1),1,atol=1e-12)
    a=g[['original_p0','original_p1','original_p2','original_p3']].to_numpy();b=g[['peer_p0','peer_p1','peer_p2','peer_p3']].to_numpy();chosen=g.chosen_identity.astype(int).to_numpy()
    assert np.allclose(g.raw,a.max(axis=1),atol=1e-12)
    assert np.allclose(g.swap_mean,((a+b)/2)[np.arange(len(g)),chosen],atol=1e-12)
    assert np.array_equal(g.ensemble_chosen.to_numpy(),((a+b)/2).argmax(axis=1))
    assert np.array_equal(g.correct.to_numpy(),(chosen==g.answer.to_numpy()).astype(int))
    cal=g[g.partition=='calibration'];dec=g[g.partition=='decision'];test=g[g.partition=='test']
    for method,methodpred in pred[pred.model==model].groupby('method'):
        r=canon[(canon.model==model)&(canon.method==method)].iloc[0]
        assert len(methodpred)==13797 and methodpred.question_id.is_unique
        accepted=methodpred[methodpred.top_half]
        assert len(accepted)==6898 and int((1-accepted.correct).sum())==r.errors
        assert math.isclose(np.mean((methodpred.score-methodpred.correct)**2),r.Brier,abs_tol=1e-12)
        canonical_checked+=1
    for new,old in [('raw_calibrated','monotone_sigmoid'),('one_query_logistic','ablation_no_stability'),('augmented_logistic','augmented_logistic'),('shallow_forest','shallow_forest')]:
        r=canon[(canon.model==model)&(canon.method==new)].iloc[0]
        m=orig[(orig.model==model)&(orig.condition=='base_original')&(orig.method==old)].iloc[0]
        rr=origrisk[(origrisk.model==model)&(origrisk.condition=='base_original')&(origrisk.method==old)&(origrisk.requested_coverage==.5)].iloc[0]
        assert math.isclose(r.Brier,m.Brier,abs_tol=1e-12) and int(r.errors)==int(rr.errors)
    fits=joblib.load(H/f'{model}_fitted_scores.joblib')
    cd=experiment.predict(fits,dec);cc=experiment.predict(fits,cal)
    for rec in threshold[threshold.model==model].itertuples():
        s=cd[rec.method];kept=s>=rec.threshold;count=int(kept.sum());errors=int((1-dec.correct.to_numpy()[kept]).sum())
        assert count==rec.decision_answered and errors==rec.decision_errors
        if count:
            if rec.rule=='bonferroni_cp':
                upper=binomtest(errors,count,alternative='less').proportion_ci(confidence_level=1-.05/(3*9*20),method='exact').high
                assert math.isclose(upper,rec.decision_bound,abs_tol=2e-11)
            assert rec.decision_bound<=rec.target+1e-12
        if rec.rule!='wilson_search' and count:
            grid=np.quantile(cc[rec.method],P['finite_grid_quantiles']);assert np.isclose(grid,rec.threshold,atol=1e-12).any()
        score=pred[(pred.model==model)&(pred.method==rec.method)];a=score.score>=rec.threshold
        assert int(a.sum())==rec.answered and int((1-score.loc[a,'correct']).sum())==rec.errors
        bound_checked+=1

alloc=read_csv(H/'repartition_allocations.csv');splits=read_csv(H/'repartition_metrics.csv')
base=f[f.model==P['primary_model']];pool=base[base.partition!='test'];testids=set(base[base.partition=='test'].question_id)
for seed,g in alloc.groupby('seed'):
    assert len(g)==1486 and g.question_id.is_unique and not set(g.question_id)&testids
    ids=set(g[g.role=='calibration'].question_id);assert len(ids)==743
    for subject,s in pool.groupby('subject'):
        assert len(set(s.question_id)&ids)==int(((base.subject==subject)&(base.partition=='calibration')).sum())
    digest=hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest();assert (splits[splits.seed==seed].calibration_id_sha256==digest).all()
assert len(splits)==3*20*9
assert len(alloc.seed.unique())==20
domain=read_csv(H/'held_out_subject_metrics.csv');assert len(domain)==3*57*4
assert not domain.subject_seen_in_fit.any() and not domain.subject_seen_in_threshold_selection.any()
for row in domain.itertuples():
    g=f[f.model==row.model]
    assert row.calibration_n==len(g[(g.partition=='calibration')&(g.subject!=row.held_out_subject)])
    assert row.decision_n==len(g[(g.partition=='decision')&(g.subject!=row.held_out_subject)])
    assert row.n==len(g[(g.partition=='test')&(g.subject==row.held_out_subject)])
for (model,method),g in domain.groupby(['model','method']):assert int(g.n.sum())==13797
assert np.allclose(domain[domain.method=='raw_calibrated'].half_errors,domain[domain.method=='raw_calibrated'].original_fit_half_errors)
ens=read_csv(H/'answer_ensemble_separate.csv')
for row in ens.itertuples():
    g=f[(f.model==row.model)&(f.partition=='test')]
    assert int(((g.ensemble_chosen!=g.chosen_identity)).sum())==row.changed_answers
    assert math.isclose(g.ensemble_correct.mean(),row.all_answer_accuracy,abs_tol=1e-12)
cost=read_csv(H/'query_cost.csv')
for row in cost.itertuples():
    if row.extra_queries and row.fewer_reference_disagreements>0:assert math.isclose(row.additional_queries_per_avoided_disagreement,row.extra_queries/row.fewer_reference_disagreements,rel_tol=1e-12)
result={'status':'passed','date':'2026-12-06','CSV_replay_float_precision':'round_trip','canonical_method_checks':canonical_checked,'threshold_checks':bound_checked,'repartition_rows':len(splits),'held_out_subject_rows':len(domain),'original_inputs_preserved':True,'new_gpu_calls':0,'human_outcomes_measured':False,'model_selection_on_test':False,'post_hoc_supplement':True}
(H/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
