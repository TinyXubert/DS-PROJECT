"""Replay the archived logits in a clean directory."""
import argparse, hashlib, json, lzma, os, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parent
main = 'mmlu_extension_20261127'
audit = 'system_audit_20261203'
extra = 'automatic_extension_20261206'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def execute(path):
    subprocess.run([sys.executable, str(path)], cwd=path.parent, check=True)

def replay(m, model, questions, protocol):
    from infer import prompt
    spec = read(root/'scores'/f'{model}.json')
    out = m/'inference'/spec['directory']
    out.mkdir(parents=True)
    target = out/'scores.jsonl'
    with lzma.open(root/'scores'/f'{model}.xz','rt') as rows, target.open('w',encoding='utf8',newline='\n') as dst:
        for line in rows:
            d = dict(zip(spec['fields'],json.loads(line)))
            q = questions[d['question_id']]
            c = d['condition']
            t, order = prompt(q,c,protocol)
            t = spec['prefix'] + t + spec['suffix']
            slot = d['logits'].index(max(d['logits']))
            identity = order[slot]
            row = {'question_id':q['question_id'],'question_group':q['question_group'],
                   'subject':q['subject'],'partition':q['partition'],'model':model,
                   'condition':c,'option_order':order,'correct_slot':order.index(q['answer']),
                   'chosen_slot':slot,'chosen_identity':identity,'correct':int(identity==q['answer']),
                   **{k:d[k] for k in spec['fields'][2:]},'rendered_prompt':t,
                   'prompt_sha256':hashlib.sha256(t.encode()).hexdigest()}
            dst.write(json.dumps(row,ensure_ascii=False)+'\n')
    assert sha(target)==spec['metadata']['scores_sha256'], model
    (out/'completed.json').write_text(json.dumps(spec['metadata']))
    print(model,'scores verified',flush=True)

def run():
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir',type=Path)
    args = parser.parse_args()
    work = root/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    for folder in (main,audit,extra):
        shutil.copytree(root/folder,work/folder)
    os.environ.update(TMPDIR=str(work),MPLCONFIGDIR=str(work/'mpl'),MPLBACKEND='Agg')
    m = work/main
    print(work,flush=True)
    sys.path.insert(0,str(m))
    raw = m/'data/raw'
    files = read(root/'results/manifest.json')['files']
    if args.raw_dir:
        raw.mkdir(parents=True,exist_ok=True)
        for name in files:
            shutil.copyfile(args.raw_dir/name,raw/name)
    execute(m/'prepare_data.py')
    for name, info in files.items():
        assert sha(raw/name)==info['sha256'],name
    path = m/'data/derived/questions.jsonl'
    assert sha(path)==read(root/'results/frozen.json')['questions_sha256']
    questions = {q['question_id']:q for q in map(json.loads,path.open(encoding='utf8'))}
    protocol = read(m/'protocol.json')
    for model in protocol['models']:
        replay(m,model,questions,protocol)
    execute(m/'analyze.py')
    execute(m/'verify.py')
    import pandas as pd
    result = m/read(m/'latest_analysis.json')['analysis_path']
    for name in ('risk_coverage.csv','probability_metrics.csv','threshold_results.csv','paired_intervals.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(result/name),pd.read_csv(root/'results/main'/name),rtol=1e-8,atol=1e-10)
    execute(work/audit/'analyze_system.py')
    print('Verified',work)

if __name__=='__main__':
    run()
