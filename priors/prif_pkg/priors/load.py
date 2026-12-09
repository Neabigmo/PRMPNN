"""Strict loaders for the user's existing trained experts. No silent fallback."""
from __future__ import annotations
import importlib
import importlib.util
import json
import sys
from pathlib import Path
import torch
from .mpnn import MPNNPrior
from ..schema import AA,RNA,ATOMS
from ..runtime import file_sha256,digest
from ..vendor.mpnn import ProteinMPNN


def load_checkpoint(path,unsafe=False):
    p=Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'Existing prior checkpoint not found: {p}')
    checkpoint=torch.load(p,map_location='cpu',weights_only=not unsafe)
    state=checkpoint.get('model_state_dict',checkpoint.get('state_dict',checkpoint))
    if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError('Unsupported checkpoint schema; expected tensor state_dict/model_state_dict')
    if all(k.startswith('module.') for k in state):
        state={k[7:]:v for k,v in state.items()}
    return checkpoint,state


def source_hashes(paths):
    out={}
    for root in paths:
        root=Path(root)
        candidates=sorted(root.rglob('*.py')) if root.is_dir() else [root]
        for file in candidates:
            if file.is_file() and '__pycache__' not in str(file):
                key=(Path(root.name)/file.relative_to(root)).as_posix() if root.is_dir() else root.name
                if key in out:
                    raise ValueError(f'Duplicate upstream source identity: {key}')
                out[key]=file_sha256(file)
    return out


def _dynamic_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load source: {path}')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_protein(config,device,scoring):
    checkpoint,state=load_checkpoint(config['checkpoint'],config.get('allow_unsafe_checkpoint',False))
    dim=int(state['W_e.weight'].shape[0])
    layers=lambda prefix:len({key.split('.')[1] for key in state if key.startswith(prefix+'.')})
    num_edges=checkpoint.get('num_edges',config.get('num_edges'))
    if num_edges is None:
        raise ValueError('Protein checkpoint does not record num_edges; specify the training value explicitly')
    cls=ProteinMPNN
    path=config.get('source_file')
    sources=source_hashes([path]) if path else source_hashes([Path(__file__).parents[1]/'vendor'/'mpnn.py'])
    if path:
        cls=_dynamic_module(Path(path),'prif_external_protein').ProteinMPNN
    model=cls(num_letters=state['W_out.weight'].shape[0],vocab=state['W_s.weight'].shape[0],
              node_features=dim,edge_features=dim,hidden_dim=dim,
              num_encoder_layers=layers('encoder_layers'),num_decoder_layers=layers('decoder_layers'),
              k_neighbors=int(num_edges),augment_eps=0.,dropout=0.,ca_only=False)
    model.load_state_dict(state,strict=True)
    alphabet=config.get('checkpoint_alphabet','ACDEFGHIKLMNPQRSTVWYX')
    token_ids=[alphabet.index(a) for a in AA]
    return MPNNPrior(model,token_ids,'protein',device,**scoring,
                     provenance={'checkpoint_sha256':file_sha256(config['checkpoint']),'sources':sources,
                                 'num_edges':int(num_edges),'checkpoint_alphabet':alphabet})


def load_rna(config,device,scoring):
    cfg_path=Path(config['config'])
    if not cfg_path.is_file():
        raise FileNotFoundError(f'Original RNA prior training configuration missing: {cfg_path}')
    cfg=json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    training_root=Path(config.get('training_root',cfg_path.parents[2])).resolve()
    official=Path(config.get('official_root',training_root/'third_party_na_mpnn')).resolve()
    if not (training_root/'rna_prior'/'model.py').is_file() or not (official/'na_data_utils.py').is_file():
        raise FileNotFoundError('RNA archive must provide rna_prior/model.py and third_party_na_mpnn/na_data_utils.py; see docs/PRIOR_INTERFACE.md')
    if any(a not in ATOMS for a in cfg['atom_list_to_save']):
        raise ValueError('RNA prior atom list includes target base/sidechain atoms; cannot expose them in joint inverse folding')
    for p in (training_root,official):
        if str(p) not in sys.path:
            sys.path.insert(0,str(p))
    # Names match the user's original core package loader. Verify origin to avoid
    # a different installed na_data_utils/rna_prior silently being reused.
    na_data=importlib.import_module('na_data_utils')
    rna_model=importlib.import_module('rna_prior.model')
    if Path(na_data.__file__).resolve().parent!=official:
        raise ImportError('na_data_utils namespace conflict; start a clean process with the configured archive')
    if not Path(rna_model.__file__).resolve().is_relative_to(training_root):
        raise ImportError('rna_prior namespace conflict')
    metadata=na_data.PDBDataset(cif_parser=None,pdb_parser=None,atom_list_to_save=cfg['atom_list_to_save'],
                               parse_protein=cfg.get('parse_protein',0),parse_dna=cfg.get('parse_dna',0),
                               parse_rna=cfg.get('parse_rna',1),parse_rna_as_dna=cfg.get('parse_rna_as_dna',0),
                               na_shared_tokens=cfg.get('na_shared_tokens',1),crop_large_structures=0,
                               batch_tokens=cfg.get('batch_tokens',6000),
                               na_ref_atom=cfg['model'].get('na_ref_atom',"C1'"),parse_ppms=0)
    rna_model.OFFICIAL_ROOT=official
    model=rna_model.build_inference_model(metadata,cfg,torch.device(device))
    _,state=load_checkpoint(config['checkpoint'],config.get('allow_unsafe_checkpoint',False))
    model.load_state_dict(state,strict=True)
    # Noise must be disabled for a fixed statistical score/candidate cache.
    for module in model.modules():
        for name in ('augment_eps','protein_augment_eps','dna_augment_eps','rna_augment_eps'):
            if hasattr(module,name):
                setattr(module,name,0.)
    token_ids=[int(metadata.restype_to_int[b]) for b in RNA]
    return MPNNPrior(model,token_ids,'rna',device,metadata=metadata,**scoring,
                     provenance={'checkpoint_sha256':file_sha256(config['checkpoint']),
                                 'config_sha256':file_sha256(cfg_path),
                                 'sources':source_hashes([training_root/'rna_prior',official]),
                                 'original_model_builder':'rna_prior/model.py'})


def load_priors(config,device='cpu'):
    scoring=dict(config.get('scoring',{}))
    permitted={'seed','order_mode','candidate_batch','score_mode'}
    if set(scoring)-permitted:
        raise ValueError(f'Unknown scoring settings: {set(scoring)-permitted}')
    return (load_protein(config['protein'],device,scoring),load_rna(config['rna'],device,scoring))
