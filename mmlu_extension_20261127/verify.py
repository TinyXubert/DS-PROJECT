"""Independent data, score and saved-metric checks, usable before or after full analysis."""
from pathlib import Path
import datetime,hashlib,json,re,unicodedata
import numpy as np
import pandas as pd
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def normalize(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().casefold()
def normalize_choice(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s)).strip()
def main():
 p=json.loads((HERE/'protocol.json').read_text());frozen=json.loads((HERE/'data/derived/frozen.json').read_text());manifest=json.loads((HERE/'data/raw/manifest.json').read_text())
 assert sha(HERE/'protocol.json')==frozen['protocol_sha256'];assert sha(HERE/'data/derived/questions.jsonl')==frozen['questions_sha256']
 assert sha(HERE/'data/raw/manifest.json')==frozen['raw_manifest_sha256'];assert sha(HERE/'data/derived/audit.json')==frozen['audit_sha256']
 for file,record in manifest['files'].items():assert sha(HERE/'data/raw'/file)==record['sha256']
 questions=[json.loads(line) for line in (HERE/'data/derived/questions.jsonl').open()];byid={r['question_id']:r for r in questions}
 assert len(byid)==len(questions);groups=set()
 for q in questions:
  group=hashlib.sha256(normalize(q['question']).encode()).hexdigest();assert group==q['question_group'] and group not in groups;groups.add(group)
  assert len(q['choices'])==4 and len(set(normalize_choice(c) for c in q['choices']))==4 and q['answer'] in range(4)
  assert q['official_split']==('test' if q['partition']=='test' else 'dev' if q['partition']=='pipeline_check' else 'validation')
 exclusions=json.loads((HERE/'data/derived/exclusions.json').read_text());assert not set(r['question_id'] for r in exclusions)&set(byid)
 assert len(questions)+len(exclusions)==sum(p['official_counts'][s] for s in ['dev','validation','test'])
 assert pd.Series([r['partition'] for r in questions]).value_counts().to_dict()==frozen['counts']
 status={'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'dataset_hashes_and_roles_verified':True,'original_questions':len(questions),'retained_counts':frozen['counts'],'excluded_records':len(exclusions),'pilot_completions':{},'full_completions':{},'analysis_verified':False,'human_review_complete':False}
 for name in p['models']:
  for kind,ispilot in [('pilot_completions',True),('full_completions',False)]:
   candidates=[f for f in (HERE/'inference').glob(name+'_*/completed.json') if json.loads(f.read_text())['pilot']==ispilot and json.loads(f.read_text())['protocol_sha256']==sha(HERE/'protocol.json')]
   if not candidates:continue
   complete=sorted(candidates)[-1];meta=json.loads(complete.read_text());scores=complete.parent/'scores.jsonl'
   assert meta['protocol_sha256']==sha(HERE/'protocol.json') and meta['questions_sha256']==frozen['questions_sha256']
   assert sha(scores)==meta['scores_sha256'];assert len(meta['choice_token_ids'])==len(set(meta['choice_token_ids']))==4
   records=[json.loads(line) for line in scores.open()];seen=set()
   for r in records:
    key=(r['question_id'],r['condition']);assert key not in seen;seen.add(key);q=byid[r['question_id']]
    order=p['permuted_original_indices'] if r['condition'].endswith('permuted') else list(range(4))
    assert r['option_order']==order and r['correct_slot']==order.index(q['answer'])
    logits=np.array(r['logits'],dtype=float);prob=np.exp(logits-logsumexp(logits));chosen=int(logits.argmax())
    assert len(logits)==4 and np.isfinite(logits).all();assert np.allclose(prob,r['conditional_probabilities'],atol=3e-7)
    assert np.isclose(np.exp(logsumexp(logits)-r['full_vocab_log_normalizer']),r['choice_mass'],atol=3e-6)
    assert r['chosen_slot']==chosen and r['chosen_identity']==order[chosen]
    assert r['correct']==int(order[chosen]==q['answer']) and r['partition']==q['partition']
    assert hashlib.sha256(r['rendered_prompt'].encode()).hexdigest()==r['prompt_sha256']
    assert q['question'] in r['rendered_prompt'];assert 0<r['input_tokens']<=p['max_input_tokens']
   expected=set(q['question_id'] for q in questions if q['partition']=='pipeline_check') if ispilot else set(q['question_id'] for q in questions if q['partition']!='pipeline_check')
   if ispilot:expected=set(sorted(expected)[:8])
   assert seen=={(qid,c) for qid in expected for c in p['conditions']}
   assert len(records)==meta['records']==len(expected)*4
   status[kind][name]={'path':str(complete.parent.relative_to(HERE)),'records':len(records),'questions':len(expected),'max_input_tokens':meta['max_input_tokens_observed']}
 if (HERE/'latest_analysis.json').exists():
  pointer=json.loads((HERE/'latest_analysis.json').read_text());out=HERE/pointer['analysis_path'];assert sha(out/'summary.json')==pointer['summary_sha256']
  summary=json.loads((out/'summary.json').read_text());assert summary['protocol_sha256']==sha(HERE/'protocol.json')
  predictions=pd.read_csv(out/'predictions.csv');metric=pd.read_csv(out/'probability_metrics.csv');risk=pd.read_csv(out/'risk_coverage.csv');threshold=pd.read_csv(out/'threshold_results.csv');fits=json.loads((out/'fitted_scores.json').read_text())
  for model,record in fits.items():assert set(record['fit_ids'])==set(q['question_id'] for q in questions if q['partition']=='calibration')
  for _,row in metric.iterrows():
   g=predictions[(predictions.model==row['model'])&(predictions.partition=='test')&(predictions.condition==row.condition)]
   assert row.n==len(g)==frozen['counts']['test'];assert np.isclose(row.Brier,np.mean((g[row['method']]-g.correct)**2));assert np.isclose(row.accuracy,g.correct.mean())
  for _,row in risk.iterrows():
   g=predictions[(predictions.model==row['model'])&(predictions.partition=='test')&(predictions.condition==row.condition)].copy();method=row['method'];g['_tie']=g.logit_raw if method in ['raw','monotone_sigmoid'] else 0
   ranked=g.sort_values([method,'_tie','question_id'],ascending=[False,False,True]);n=max(1,int(np.floor(row.requested_coverage*len(g))));errors=int((1-ranked.iloc[:n].correct).sum())
   assert row.answered==n and row.errors==errors;assert np.isclose(row.risk,errors/n)
  for _,row in threshold.iterrows():
   g=predictions[(predictions.model==row['model'])&(predictions.partition=='test')&(predictions.condition==row.condition)];accepted=g[row['method']]>=row.threshold;n=int(accepted.sum());errors=int((1-g.loc[accepted,'correct']).sum());assert n==row.answered and errors==row.errors
   assert np.isclose(row.coverage,n/len(g));assert (pd.isna(row.risk) and n==0) or (n>0 and np.isclose(row.risk,errors/n))
  status['analysis_verified']=True;status['analysis_path']=pointer['analysis_path'];status['metric_rows_checked']=len(metric);status['risk_rows_checked']=len(risk)
 status['status']='analysis verified' if status['analysis_verified'] else 'full scores verified; analysis pending' if len(status['full_completions'])==3 else 'pilot verified; full study pending' if len(status['pilot_completions'])==3 else 'data verified; pilot incomplete'
 (HERE/'VERIFICATION.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2))
if __name__=='__main__':main()
