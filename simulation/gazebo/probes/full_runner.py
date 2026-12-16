"""E17 long-running offline driver. No permission prompts, publishing or robot commands.

Starts after the six independent extraction processes have been launched.
A stage only completes after normal exit and validation of its required output.
Logs and results live outside the repository. Never combine partial runs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from full_data import file_hash
from full_extract import EXPECTED
from paired_prepare import ORDER

P = Path(__file__).resolve().parent


def sealed(file, name):
    """Reject partial/test extractions even if their first timestamps match."""
    meta = json.loads(file.read_bytes())
    size, start, _ = EXPECTED[name]
    if (meta.get('owner') != name or meta.get('bag_bytes') != size
            or meta.get('t0') != start or meta.get('hz') != 6
            or len(meta.get('bag_sha256', '')) != 64
            or not meta.get('samples')
            or sum(b['frames'] for b in meta['blocks']) != meta['samples']):
        raise ValueError(f'Incomplete benchmark recording: {name}')
    return file_hash(file)


def atomic(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


@contextmanager
def lock(job):
    with (job/'runner.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def launch(cfg):
    job, labels, solver = cfg.job, cfg.labels, cfg.solver
    root, reports = job/'data', job/'results'
    with lock(job):
        for d in (job/'log',job/'state',job/'surveys'):
            d.mkdir(exist_ok=True)
        gpu = threading.Lock()
        cpu = threading.Semaphore(2)
        profile = {'methods': 'Table II paired replay', 'vio': str(cfg.vio) if cfg.vio else None,
                   'inputs': {n:file_hash(labels/(n+'.csv')) for n in ORDER},
                   'solver': file_hash(solver/'clipperpy.so')}
        if (job/'profile.json').exists():
            if json.loads((job/'profile.json').read_bytes())!=profile:
                raise ValueError('Different input profile; use a separate job')
        atomic(job/'profile.json',profile)

        def step(key, name, args, marker, *, original=False, mapping=False):
            log = job/'log'/(key+'.log')
            flag = job/'state'/(key+'.json')
            if flag.exists():
                last = json.loads(flag.read_bytes())
                if (last.get('state')=='done' and marker.is_file()
                        and last['digest']==file_hash(marker)):
                    return
            if marker.exists():
                raise FileExistsError('Refusing to overwrite an unsealed result: '+str(marker))
            env = dict(os.environ)
            if original:
                env['PYTHONPATH'] = str(solver)+os.pathsep+env.get('PYTHONPATH','')
            if mapping:
                env.update(cfg.mapping['env'])
            cmd = [sys.executable,'-u',str(P/(name+'.py')),*map(str,args)]
            state = dict(name=key,state='running',start=time.time())
            atomic(flag,state)
            print('Start', key, flush=True)
            with log.open('ab') as stream:
                status = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env)
            if status.returncode or not marker.is_file():
                atomic(flag,dict(state,state='failed',finish=time.time(),rc=status.returncode))
                raise RuntimeError('Stage failed, inspect '+str(log))
            atomic(flag,dict(state,state='done',finish=time.time(),digest=file_hash(marker)))
            print('Complete',key,flush=True)

        def local(name):
            file = job/'raw'/name/'manifest.json'
            start = time.monotonic()
            while not file.exists():
                if time.monotonic()-start > cfg.wait_hours*3600:
                    raise RuntimeError(f'No sealed input for {name}')
                time.sleep(4)
            expected = sealed(file,name)
            args = [job/'raw',name,root]
            if cfg.vio:
                args.extend(['--vio',cfg.vio])
            with cpu:
                step('data-'+name,'full_data',args,root/name/'index.json')
                index = json.loads((root/name/'index.json').read_bytes())
                if index['diagnostic']['raw_manifest'] != expected:
                    raise ValueError('Different recording under sealed stage: ' + name)
            with gpu:
                step('features-'+name,'full_semantic',[root,name,job/'surveys'/name],
                     root/name/'features.json')

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(local, ORDER))
        step('cohort','paired_cohort',[root,labels,reports],reports/'cohort.json')

        def compare(bank, mode, src):
            dest = reports/(bank+'.npz')
            step(bank,'full_pairs',[src,dest,'--mode',mode,'--workers',cfg.workers],
                 dest,original=mode=='semantic')

        def maps():
            compare('layout','layout',root)
            compare('semantic','semantic',root)

        def image_checks():
            step('images','full_given',[root,reports/'pairs.json',reports/'images.json'],
                 reports/'images.json')
            step('blind','full_blind',[root,job/'surveys',reports/'blind.json','--workers',cfg.workers],
                 reports/'blind.json')

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(maps)
            b = pool.submit(image_checks)
            a.result()
            b.result()
        score = [root,labels,reports]
        step('score','full_score',[*score,reports/'score.json'],reports/'score.json')
        step('summary','full_report',[job,reports/'score.json',reports/'summary.json'],
             reports/'summary.json')
        step('combined','full_fusion',[job,reports/'combined.json'],reports/'combined.json')
        step('combined-score','full_fusion_score',[job,labels,reports/'combined-score.json'],
             reports/'combined-score.json')

        if cfg.mapping:
            (job/'native').mkdir(exist_ok=True)
            for name in ORDER:
                segment = job/'native'/(name+'.npz')
                step('roman-'+name,'full_roman_mapping',
                     [job/'raw',root,name,cfg.mapping['weights'],segment,'--device',cfg.mapping['device']],
                     segment,mapping=True)
                step('convert-'+name,'full_native',[root,name,segment,job/'native'],
                     job/'native'/name/'index.json')
            compare('native','semantic',job/'native')
            step('final','full_score',[*score,reports/'complete.json','--native'],reports/'complete.json')
            step('report','full_report',[job,reports/'complete.json',reports/'report.json'],
                 reports/'report.json')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('job','labels','solver'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--vio',type=Path)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--wait-hours',type=float,default=12)
    cli.add_argument('--mapping',type=Path,help='Optional external ROMAN environment profile')
    args = cli.parse_args()
    if args.mapping:
        args.mapping = json.loads(args.mapping.read_bytes())
        if set(args.mapping)!= {'weights','device','env'}:
            raise ValueError('Specify weights, device and env for isolated upstream code')
        allowed = {'XDG_CACHE_HOME','MPLCONFIGDIR','YOLO_AUTOINSTALL','TORCH_FORCE_WEIGHTS_ONLY_LOAD',
                   'OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MPLBACKEND','PYTHONPATH'}
        if not args.mapping['env'].keys() <= allowed or args.mapping['env'].get('TORCH_FORCE_WEIGHTS_ONLY_LOAD') != '1':
            raise ValueError('Unexpected mapping environment')
    launch(args)
