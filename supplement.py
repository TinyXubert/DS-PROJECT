"""Use a completed reproduction for the post-hoc checks."""
from reproduce import root, main, extra, sha, read, execute
import json, argparse

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('run', help='Run directory printed by reproduce.py')
    work = (root/parser.parse_args().run).resolve()
    assert work.parent == root/'runs'
    pointer = work/main/'latest_analysis.json'
    result = work/main/read(pointer)['analysis_path']
    assert sha(result/'summary.json') == read(pointer)['summary_sha256']
    config = read(root/extra/'protocol.json')
    # Only the timestamped path and the pointer change. All data hashes stay pinned.
    config['inputs'] = {key.replace('20261127T082805409046Z',result.name):
                        sha(pointer) if key == main+'/latest_analysis.json' else value
                        for key,value in config['inputs'].items()}
    folder = work/extra
    if (folder/'RUN_LOCK.json').exists():
        raise FileExistsError('Use a fresh reproduction to preserve the previous experiment.')
    (folder/'protocol.json').write_text(json.dumps(config,indent=2))
    execute(folder/'run_experiments.py')
    execute(folder/'verify_experiments.py')
