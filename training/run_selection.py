"""Train M1/M2/M3 sequentially in one process, sharing immutable CPU inputs."""
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import fcntl
import gc
import json
import sys
import torch
from training import train
from training.selector import validation_score


def main():
    root=Path.cwd()
    output=(root/"weights").resolve().parent/"results/benchmark/validation"
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ranking=[]
        for mode,name in [('M1','candidate_orthogonal'),('M2','candidate_shared'),('M3','candidate_iterative')]:
            folder=output/name
            folder.mkdir(exist_ok=True)
            weight=root/'weights/prmpnn'/f'{name}.pt'
            report=folder/'validation.json'
            if not (weight.exists() and report.exists()):
                sys.argv=['training.train','--mode',mode,'--epochs','6','--validation-count','0',
                          '--validation-dir',str(folder/'epochs'),'--output',str(weight)]
                with (folder/'train.log').open('a',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
                    train.main()
                gc.collect()
                torch.cuda.empty_cache()
            data=json.loads(report.read_text())
            if data['source_count']!=205: raise RuntimeError('incomplete Val-205')
            ranking.append({'checkpoint':str(weight),'evaluation':str(report),'mode':mode,'score':validation_score(data['summary'])})
            print(json.dumps({'completed':mode,'score':ranking[-1]['score']}),flush=True)
        (output/'final_ranking.json').write_text(json.dumps({'split':'val','ranked':sorted(ranking,key=lambda x:x['score'],reverse=True)},indent=2))

if __name__=='__main__': main()
