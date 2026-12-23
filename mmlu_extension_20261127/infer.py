"""Frozen-weight, native-template four-option MMLU scoring; retains every logit and run."""
from pathlib import Path
import argparse,datetime,hashlib,inspect,json,os,sys,time,traceback,subprocess
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent
for key,sub in [('TMPDIR','tmp'),('HF_HOME','hf'),('HF_MODULES_CACHE','hf/modules'),('TORCH_HOME','torch'),('XDG_CACHE_HOME','cache')]:
 p=HERE/'.runtime'/sub;p.mkdir(parents=True,exist_ok=True);os.environ.setdefault(key,str(p))
os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def prompt(q,condition,p):
 order=p['permuted_original_indices'] if condition.endswith('permuted') else list(range(4))
 text=p['prompts'][condition.split('_')[0]]+'\n\nQuestion: '+q['question']+'\n'+'\n'.join(f'{chr(65+i)}. {q["choices"][j]}' for i,j in enumerate(order))+'\nAnswer:'
 return text,order

def main(a):
 os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
 import torch,transformers
 from transformers import AutoTokenizer,AutoProcessor,AutoModel,Qwen3VLForConditionalGeneration,LlavaForConditionalGeneration
 torch.set_num_threads(4)
 p=json.loads((HERE/'protocol.json').read_text());frozen=json.loads((HERE/'data/derived/frozen.json').read_text())
 assert frozen['protocol_sha256']==sha(HERE/'protocol.json') and frozen['questions_sha256']==sha(HERE/'data/derived/questions.jsonl')
 torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.is_available();free,_=torch.cuda.mem_get_info();assert free>24*1024**3, f'Need 24 GiB free, found {free/1024**3:.1f}'
 qs=[json.loads(s) for s in (HERE/'data/derived/questions.jsonl').open()]
 if a.pilot:qs=[q for q in qs if q['partition']=='pipeline_check'][:8]
 else:qs=[q for q in qs if q['partition'] in ['calibration','decision','test']]
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=HERE/'inference'/f'{a.model}_{stamp}';out.mkdir(parents=True)
 config=json.loads((PROJECT/'configs/models.json').read_text())
 if a.model=='internvl35_8b':
  path='/models/InternVL3_5-8B';manifest=PROJECT/'internvl_extension_20261117/model_manifest.json'
  entries=json.loads(manifest.read_text())['files']
 else:
  path=config[a.model]['path'];manifest=PROJECT/'model_manifests'/f'{a.model}.json';entries=json.loads(manifest.read_text())['local_checkpoint_files']
 meta={'model':a.model,'pilot':a.pilot,'questions':len(qs),'conditions':p['conditions'],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':sha(HERE/'protocol.json'),'questions_sha256':frozen['questions_sha256'],'source_sha256':sha(__file__),'model_manifest_sha256':sha(manifest),'checkpoint':path,'device':torch.cuda.get_device_name(),'physical_gpu':a.gpu,'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'precision':'bfloat16','attention':'sdpa','batch_size':p['batch_size'],'base_weights_updated':False,'test_labels_used_for_fitting':False}
 save(out/'metadata.json',meta);(out/'infer_source.py').write_bytes(Path(__file__).read_bytes());(out/'protocol.json').write_bytes((HERE/'protocol.json').read_bytes())
 (out/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
 try:
  for filename,record in entries.items():assert sha(Path(path)/filename)==record['sha256'],filename
  print('CHECKPOINT_HASHES_VERIFIED',a.model,flush=True);start=time.perf_counter()
  if a.model=='internvl35_8b':
   tokenizer=AutoTokenizer.from_pretrained(path,trust_remote_code=True,local_files_only=True,use_fast=True)
   model=AutoModel.from_pretrained(path,trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,use_flash_attn=False,low_cpu_mem_usage=True,device_map={'':0}).eval();model.language_model.config._attn_implementation='sdpa';forward=model.language_model
   def render(text):
    conv=model.conv_template.copy();conv.system_message=model.system_message;conv.append_message(conv.roles[0],text);conv.append_message(conv.roles[1],None);return conv.get_prompt()
   completion=lambda x:x
  elif a.model=='qwen3_vl_8b':
   processor=AutoProcessor.from_pretrained(path,local_files_only=True);tokenizer=processor.tokenizer
   render=lambda text:processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':text}]}],tokenize=False,add_generation_prompt=True)
   completion=lambda x:x;model=Qwen3VLForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',low_cpu_mem_usage=True,local_files_only=True).eval();forward=model
  else:
   tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True);render=lambda text:f'USER: {text}\nASSISTANT:';completion=lambda x:' '+x
   model=LlavaForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',low_cpu_mem_usage=True,local_files_only=True).eval();forward=model
  tokenizer.padding_side='left'
  if tokenizer.pad_token_id is None:tokenizer.pad_token_id=tokenizer.eos_token_id
  sample=render(prompt(qs[0],'base_original',p)[0]);prefix=tokenizer.encode(sample,add_special_tokens=True);choice_ids=[]
  for letter in 'ABCD':
   full=tokenizer.encode(sample+completion(letter),add_special_tokens=True);assert full[:-1]==prefix and len(full)==len(prefix)+1;choice_ids.append(full[-1])
  assert len(set(choice_ids))==4
  meta.update({'choice_token_ids':choice_ids,'sample_rendered_prompt':sample,'load_seconds':time.perf_counter()-start});save(out/'metadata.json',meta)
  print('TOKEN_CHECK',a.model,choice_ids,flush=True)
  tasks=[(q,c) for q in qs for c in p['conditions']];done=0;max_length=0;start=time.perf_counter();supports_last='logits_to_keep' in inspect.signature(forward.forward).parameters
  with (out/'scores.jsonl').open('w',buffering=1) as output,torch.inference_mode():
   for off in range(0,len(tasks),p['batch_size']):
    chunk=tasks[off:off+p['batch_size']];texts=[];orders=[]
    for q,c in chunk:
     text,order=prompt(q,c,p);text=render(text);prefix=tokenizer.encode(text,add_special_tokens=True)
     for letter,token in zip('ABCD',choice_ids):assert tokenizer.encode(text+completion(letter),add_special_tokens=True)==prefix+[token]
     texts.append(text);orders.append(order)
    enc=tokenizer(texts,padding=True,return_tensors='pt',add_special_tokens=True);lengths=enc['attention_mask'].sum(1);max_length=max(max_length,int(lengths.max()))
    assert max_length<=p['max_input_tokens'],f'Input too long ({max_length}); no silent truncation'
    enc={k:v.to('cuda:0') for k,v in enc.items()};result=forward(**enc,use_cache=False,**({'logits_to_keep':1} if supports_last else {}))
    logits=result.logits[:,-1,:].float();selected=logits[:,choice_ids];logz=logits.logsumexp(-1);mass=(selected.logsumexp(-1)-logz).exp();prob=selected.softmax(-1);chosen=selected.argmax(-1)
    for j,((q,c),order) in enumerate(zip(chunk,orders)):
     slot=int(chosen[j]);identity=order[slot];correct_slot=order.index(q['answer'])
     row={'question_id':q['question_id'],'question_group':q['question_group'],'subject':q['subject'],'partition':q['partition'],'model':a.model,'condition':c,'option_order':order,'correct_slot':correct_slot,'chosen_slot':slot,'chosen_identity':identity,'correct':int(identity==q['answer']),'logits':selected[j].cpu().tolist(),'conditional_probabilities':prob[j].cpu().tolist(),'full_vocab_log_normalizer':float(logz[j]),'choice_mass':float(mass[j]),'input_tokens':int(lengths[j]),'rendered_prompt':texts[j],'prompt_sha256':hashlib.sha256(texts[j].encode()).hexdigest()}
     output.write(json.dumps(row,ensure_ascii=False)+'\n');done+=1
    del result,logits,enc
    if off%800==0 or done==len(tasks):print('PROGRESS',a.model,done,'/',len(tasks),round(time.perf_counter()-start,2),'seconds',flush=True)
  meta.update({'records':done,'max_input_tokens_observed':max_length,'scoring_seconds':time.perf_counter()-start,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scores_sha256':sha(out/'scores.jsonl'),'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()})
  save(out/'metadata.json',meta);save(out/'completed.json',meta);print('COMPLETED',out,flush=True)
 except BaseException:
  (out/'failure.log').write_text(traceback.format_exc());print('FAILED',out,flush=True);raise
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--model',choices=['qwen3_vl_8b','llava_15_7b','internvl35_8b'],required=True);a.add_argument('--gpu',default='0');a.add_argument('--pilot',action='store_true');main(a.parse_args())
