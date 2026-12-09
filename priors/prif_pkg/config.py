"""Single configuration entrypoint. All relative paths use project_root."""
from __future__ import annotations
from pathlib import Path
import copy
import os
import yaml
from .runtime import digest


def load_config(path):
    path=Path(path).resolve()
    cfg=yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg,dict):
        raise ValueError('Configuration must be a YAML mapping')
    root=Path(os.path.expandvars(cfg.get('project_root','..'))).expanduser()
    root=(path.parent/root).resolve() if not root.is_absolute() else root.resolve()
    cfg['project_root']=str(root)
    path_fields={
        'records','splits','source_records','source_splits','raw_root','cache_dir',
        'run_dir','checkpoint','config','training_root','official_root','source_file',
    }
    def resolve(mapping):
        for key,value in list(mapping.items()):
            if isinstance(value,dict):
                resolve(value)
            elif key in path_fields and isinstance(value,str) and value:
                p=Path(os.path.expandvars(value)).expanduser()
                mapping[key]=str((root/p).resolve() if not p.is_absolute() else p.resolve())
    resolve(cfg)
    for section in ('data','priors','geometry','adapter','training','runtime'):
        if section not in cfg:
            raise ValueError(f'Missing configuration section {section}')
    cfg['_config_path']=str(path)
    return cfg


def training_identity(cfg):
    # Resume must preserve scientific and optimization semantics. Execution
    # paths and logging cadence can move; data/cache fingerprints are separate.
    c=copy.deepcopy(cfg)
    for field in ('project_root','_config_path','run_dir'):
        c.pop(field,None)
    c.pop('data',None)
    c.pop('priors',None)
    runtime=c.get('runtime',{})
    for field in ('device','cpu_fraction','loader_workers','checkpoint_every','tensorboard','log_every'):
        runtime.pop(field,None)
    return digest(c)
