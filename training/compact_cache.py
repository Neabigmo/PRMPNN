"""Rewrite Train/Val frozen contexts in float16, retaining identical quantized values."""
from pathlib import Path
import json
import torch
import pri.priors
from data_pipeline.splits import SplitManifests
from training.build_cache import move_static


def main():
    root=Path.cwd()
    split=SplitManifests(root)
    names=sorted(set(split.rows('train')+split.rows('val')))
    before=after=done=0
    for cid in names:
        path=root/'cache/encoded'/f'{cid}.pt'
        if not path.exists(): continue
        before+=path.stat().st_size
        source=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        compact=move_static(source,'cpu',compact=True)
        if any(c.h.dtype!=torch.float16 or c.e.dtype!=torch.float16 or hasattr(c,'_static_decoder_cache') for c in source):
            partial=path.with_suffix('.partial')
            torch.save(compact,partial)
            checked=torch.load(partial,map_location='cpu',weights_only=False,mmap=True)
            for a,b in zip(compact,checked):
                for key in ('h','e','idx','mask','order'):
                    if not torch.equal(getattr(a,key),getattr(b,key)):
                        raise RuntimeError(f'cache conversion changed {cid} {key}')
            del checked
            partial.replace(path)
        after+=path.stat().st_size
        done+=1
        del source,compact
        if done%100==0: print(json.dumps({'done':done,'before_gib':before/2**30,'after_gib':after/2**30}),flush=True)
    print(json.dumps({'done':done,'before_gib':before/2**30,'after_gib':after/2**30,'saved_gib':(before-after)/2**30}),flush=True)

if __name__=='__main__': main()
