"""Local human-review routing for archived answers; no deployment or AI adjudication."""
from pathlib import Path
import argparse,json,datetime,hashlib,csv
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
EXT=HERE.parent/'mmlu_extension_20261127'
REVIEW_FIELDS=['reviewer','reviewed_at','decision','corrected_option','source_url','reason']
DECISIONS={'approve_original','correct_answer','withhold'}

def prepare():
    run=EXT/json.loads((EXT/'latest_analysis.json').read_text())['analysis_path']
    p=pd.read_csv(run/'predictions.csv',usecols=['model','condition','partition','question_id','subject','chosen_identity','monotone_sigmoid'])
    p=p[(p.model=='qwen3_vl_8b')&(p.condition=='base_original')&(p.partition=='test')].copy()
    thresholds=pd.read_csv(run/'threshold_results.csv')
    tau=thresholds[(thresholds.model=='qwen3_vl_8b')&(thresholds.condition=='base_original')&(thresholds.method=='monotone_sigmoid')].iloc[0].threshold
    qs=pd.read_json(EXT/'data/derived/questions.jsonl',lines=True)
    p=p.merge(qs[['question_id','question','choices']],on='question_id',validate='one_to_one').sort_values('question_id').reset_index(drop=True)
    p['selected_option']=p.chosen_identity.map(lambda x:'ABCD'[int(x)])
    p['automated_recommendation']=np.where(p.monotone_sigmoid>=tau,'release','pause')
    candidates=p[p.automated_recommendation=='release'].question_id.to_numpy()
    sample=set(np.random.default_rng(20261203).choice(candidates,30,replace=False))
    p['queue_reason']=['low_score' if a=='pause' else 'random_release_audit' if i in sample else '' for a,i in zip(p.automated_recommendation,p.question_id)]
    p['choices']=p.choices.map(lambda x:json.dumps(x,ensure_ascii=False))
    p=p[['question_id','subject','question','choices','selected_option','monotone_sigmoid','automated_recommendation','queue_reason']]
    p.to_csv(HERE/'automated_recommendations.csv',index=False)
    target=HERE/'review_queue.csv'
    queue=p[p.queue_reason!=''].copy()
    for field in REVIEW_FIELDS:queue[field]=''
    if not target.exists():queue.to_csv(target,index=False)
    else:
        existing=pd.read_csv(target,keep_default_na=False)
        if set(existing.question_id)!=set(queue.question_id):raise ValueError('Existing queue differs; preserve it and create a separately dated review batch.')
    manifest={'date':'2026-12-03','queue_rows':len(queue),'paused_requiring_review':int((p.automated_recommendation=='pause').sum()),'random_release_audit_rows':30,'random_seed':20261203,'reference_labels_hidden':True,'human_judgments_created':False,'original_threshold_changed':False,'status':'routing prepared; member review and workflow efficacy not completed','source_predictions_sha256':hashlib.sha256((run/'predictions.csv').read_bytes()).hexdigest()}
    (HERE/'REVIEW_ROUTING.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

def resolve(recommendations, reviews):
    out=recommendations.copy();known=set(out.question_id)
    if reviews.question_id.duplicated().any():raise ValueError('Duplicate question IDs in review file.')
    if not set(reviews.question_id)<=known:raise ValueError('Unknown question ID in review file.')
    out['final_status']=np.where(out.queue_reason!='','pending_human_review','auto_eligible_unreviewed')
    out['final_option']=''
    for field in ['reviewer','reviewed_at','source_url','reason']:out[field]=''
    for record in reviews.fillna('').to_dict('records'):
        action=str(record.get('decision','')).strip()
        if not action:continue
        if action not in DECISIONS:raise ValueError('Unsupported review decision: '+action)
        for field in ['reviewer','reviewed_at','reason']:
            if not str(record.get(field,'')).strip():raise ValueError('Completed decisions require '+field)
        datetime.datetime.fromisoformat(str(record['reviewed_at']).replace('Z','+00:00'))
        source=str(record.get('source_url','')).strip()
        if action!='withhold' and not source.startswith(('https://','http://')):raise ValueError('Approvals and corrections require a source URL.')
        mask=out.question_id==record['question_id']
        if action=='approve_original':
            status='source_checked_release_original';option=out.loc[mask,'selected_option'].iloc[0]
        elif action=='correct_answer':
            option=str(record.get('corrected_option','')).strip().upper()
            if option not in ['A','B','C','D']:raise ValueError('Correction requires one option A-D.')
            if option==out.loc[mask,'selected_option'].iloc[0]:raise ValueError('Use approve_original for the same option.')
            status='source_checked_release_corrected'
        else:status='withheld_by_human';option=''
        out.loc[mask,'final_status']=status;out.loc[mask,'final_option']=option
        for field in ['reviewer','reviewed_at','source_url','reason']:out.loc[mask,field]=str(record.get(field,''))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','apply'])
    parser.add_argument('--reviews',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':print(json.dumps(prepare(),indent=2));return
    if args.reviews is None:parser.error('apply requires --reviews')
    recommendations=pd.read_csv(HERE/'automated_recommendations.csv',keep_default_na=False)
    reviews=pd.read_csv(args.reviews,keep_default_na=False)
    resolved=resolve(recommendations,reviews)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest=HERE/'review_history'/stamp;dest.mkdir(parents=True)
    resolved.to_csv(dest/'decisions.csv',index=False)
    reviews.to_csv(dest/'submitted_reviews.csv',index=False)
    manifest={'status_counts':resolved.final_status.value_counts().to_dict(),'submitted_file_sha256':hashlib.sha256(args.reviews.read_bytes()).hexdigest(),'original_experiment_changed':False,'note':'Source URLs and judgments are reviewer-supplied; this program does not validate their factual correctness.'}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(dest)

if __name__=='__main__':main()
