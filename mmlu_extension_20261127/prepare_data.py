"""Pin public MMLU files, audit rows, group duplicates, freeze roles and export EDA."""
from pathlib import Path
import hashlib,json,datetime,unicodedata,re,random,collections
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().casefold()
def norm_choice(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s)).strip()
def save(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def main():
 p=json.loads((HERE/'protocol.json').read_text());raw=HERE/'data/raw';derived=HERE/'data/derived';eda=HERE/'eda'
 for d in [raw,derived,eda]:d.mkdir(parents=True,exist_ok=True)
 if (derived/'frozen.json').exists():
  f=json.loads((derived/'frozen.json').read_text());assert f['questions_sha256']==sha(derived/'questions.jsonl') and f['protocol_sha256']==sha(HERE/'protocol.json')
  print('Already frozen; keeping original data and roles.');return
 revision=p['dataset_revision'];manifest={'dataset':'cais/mmlu','revision':revision,'downloaded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_urls':p['source_urls'],'license':'MIT per pinned data card','files':{}}
 for name,path in [('README.md','README.md')]+[(s+'.parquet',f'all/{s}-00000-of-00001.parquet') for s in ['dev','validation','test']]:
  url=f'https://huggingface.co/datasets/cais/mmlu/resolve/{revision}/{path}'
  target=raw/name
  if not target.exists():
   response=requests.get(url,timeout=120);response.raise_for_status();target.write_bytes(response.content)
  manifest['files'][name]={'url':url,'bytes':target.stat().st_size,'sha256':sha(target)}
 save(raw/'manifest.json',manifest)
 rows=[];excluded=[];official={}
 for split in ['test','validation','dev']:
  frame=pd.read_parquet(raw/(split+'.parquet'));official[split]=len(frame)
  assert len(frame)==p['official_counts'][split]
  for i,r in frame.iterrows():
   qid=f'mmlu_{split}_{i:05d}';q=r['question'];choices=list(r['choices']) if r['choices'] is not None else [];reason=None
   if not isinstance(q,str) or not q.strip():reason='missing_question'
   elif len(choices)!=4 or any(not isinstance(c,str) or not c.strip() for c in choices):reason='missing_or_wrong_number_of_choices'
   elif len(set(norm_choice(c) for c in choices))!=4:reason='identical_normalized_choices'
   elif not isinstance(r['subject'],str) or not r['subject']:reason='missing_subject'
   elif not isinstance(r['answer'],(int,np.integer)) or int(r['answer']) not in range(4):reason='invalid_reference_label'
   if reason:excluded.append({'question_id':qid,'official_split':split,'reason':reason});continue
   group=hashlib.sha256(norm(q).encode()).hexdigest()
   rows.append({'question_id':qid,'official_split':split,'subject':r['subject'],'question':q,'choices':choices,'answer':int(r['answer']),'question_group':group})
 grouped=collections.defaultdict(list)
 for r in rows:grouped[r['question_group']].append(r)
 kept=[];duplicate_groups=[]
 priority={'test':0,'validation':1,'dev':2}
 for group,g in grouped.items():
  if len(g)>1:
   signatures={(tuple(sorted(norm_choice(c) for c in r['choices'])),norm_choice(r['choices'][r['answer']])) for r in g}
   conflict=len(signatures)>1
   duplicate_groups.append({'question_group':group,'members':[r['question_id'] for r in g],'official_splits':sorted(set(r['official_split'] for r in g)),'conflict':conflict})
   if conflict:
    for r in g:excluded.append({'question_id':r['question_id'],'official_split':r['official_split'],'reason':'duplicate_question_conflicting_choices_or_reference','question_group':group})
    continue
   g=sorted(g,key=lambda r:(priority[r['official_split']],r['question_id']))
   for r in g[1:]:excluded.append({'question_id':r['question_id'],'official_split':r['official_split'],'reason':'duplicate_question_keep_test_then_validation_then_dev','retained_question_id':g[0]['question_id'],'question_group':group})
  kept.append(g[0])
 validation=[r for r in kept if r['official_split']=='validation'];target=(len(validation)+1)//2
 by_subject=collections.defaultdict(list)
 for r in validation:by_subject[r['subject']].append(r)
 rng=random.Random(p['seed']);allocation={s:len(g)//2 for s,g in by_subject.items()}
 odd=sorted(s for s,g in by_subject.items() if len(g)%2);rng.shuffle(odd)
 for subject in odd[:target-sum(allocation.values())]:allocation[subject]+=1
 for subject in sorted(by_subject):
  g=sorted(by_subject[subject],key=lambda r:r['question_id']);rng.shuffle(g)
  for i,r in enumerate(g):r['partition']='calibration' if i<allocation[subject] else 'decision'
 for r in kept:
  if r['official_split']=='test':r['partition']='test'
  if r['official_split']=='dev':r['partition']='pipeline_check'
 kept.sort(key=lambda r:r['question_id'])
 assert len({r['question_group'] for r in kept})==len(kept)
 qfile=derived/'questions.jsonl';qfile.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept))
 save(derived/'exclusions.json',excluded);save(derived/'duplicate_groups.json',duplicate_groups)
 frame=pd.DataFrame(kept);frame['question_words']=frame.question.str.split().str.len();frame['answer_words']=frame.choices.map(lambda x:sum(len(c.split()) for c in x))
 counts=frame.groupby(['partition','subject']).size().rename('questions').reset_index();counts.to_csv(eda/'subject_by_partition.csv',index=False)
 sizes=frame.groupby('partition').size().to_dict();lengths=frame.groupby('partition')[['question_words','answer_words']].describe();lengths.to_csv(eda/'length_summary.csv')
 answer_counts=frame.groupby(['partition','answer']).size().rename('questions').reset_index();answer_counts.to_csv(eda/'reference_position_counts.csv',index=False)
 audit={'official_counts':official,'retained_counts':{k:int(v) for k,v in sizes.items()},'eligible_questions':len(frame),'retained_subjects':int(frame.subject.nunique()),'exclusions':len(excluded),'exclusion_reasons':dict(collections.Counter(x['reason'] for x in excluded)),'duplicate_groups':len(duplicate_groups),'cross_split_duplicate_groups':sum(len(g['official_splits'])>1 for g in duplicate_groups),'test_priority_retained':True,'no_question_group_crosses_roles':True,'split_uses_labels':False,'split_seed':p['seed'],'proposed_before_cleaning':p['planned_validation_roles'],'actual_validation_roles':{k:sizes[k] for k in ['calibration','decision']},'model_outputs_used_for_cleaning_or_split':False,'earlier_unanalysed_score_files_retained':True}
 save(derived/'audit.json',audit)
 plt.rcParams.update({'figure.dpi':130,'font.size':10})
 fig,axs=plt.subplots(1,3,figsize=(13,4))
 official_series=pd.Series(official).reindex(['validation','test','dev']);clean_series=frame.groupby('official_split').size().reindex(official_series.index)
 x=np.arange(3);axs[0].bar(x-.2,official_series.values,.4,label='Official');axs[0].bar(x+.2,clean_series.values,.4,label='After audit');axs[0].set(xticks=x,xticklabels=official_series.index,ylabel='Questions',title='Data audit retention');axs[0].legend()
 top=frame[frame.partition=='test'].subject.value_counts().head(10).sort_values();axs[1].barh([s.replace('_',' ') for s in top.index],top.values,color='#1f6686');axs[1].set(title='Largest ten test subjects',xlabel='Questions')
 for part,g in frame.groupby('partition'):axs[2].hist(g.question_words,bins=np.linspace(0,400,41),alpha=.4,label=part,density=True)
 axs[2].set(xlabel='Question words (display ≤400)',ylabel='Density',title='Length distribution by role');axs[2].legend(fontsize=8)
 fig.tight_layout();fig.savefig(eda/'data_audit.png',bbox_inches='tight');plt.close(fig)
 subject_share=counts.pivot(index='subject',columns='partition',values='questions').fillna(0);subject_share=subject_share/subject_share.sum(axis=0)
 subject_share.to_csv(eda/'subject_shares.csv')
 fig,ax=plt.subplots(figsize=(7,5));ax.scatter(subject_share['calibration'],subject_share['test'],s=18);lim=max(subject_share['calibration'].max(),subject_share['test'].max())*1.05;ax.plot([0,lim],[0,lim],'--',color='grey');ax.set(xlabel='Share of calibration questions',ylabel='Share of test questions',title='Subject balance: training vs test');fig.tight_layout();fig.savefig(eda/'subject_balance.png');plt.close(fig)
 save(derived/'frozen.json',{'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':sha(HERE/'protocol.json'),'questions_sha256':sha(qfile),'raw_manifest_sha256':sha(raw/'manifest.json'),'audit_sha256':sha(derived/'audit.json'),'source_sha256':sha(__file__),'counts':audit['retained_counts'],'note':'Frozen before scoring under corrected cleaning; earlier unanalysed score files retained. No performance results used in this correction.'})
 print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
