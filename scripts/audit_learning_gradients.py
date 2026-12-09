"""Measure actual deployed CE gradients by parameter on every Val complex."""
import json
import sys
from pathlib import Path
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from scripts.audit_same_history_counterfactual import _load_minimal_model, _model_inputs
from scripts.train_prmpnn import _prepare, _load_jsonl, _install_pri_root
config = yaml.safe_load((root/'configs/benchmark_minimal_bilateral.yaml').read_text())
_install_pri_root(config)
from pri import priors
from prmpnn_benchmark.audit import interface_contact_pairs_from_payload, interface_masks_from_payload
from prmpnn_benchmark.data import backbone_from_payload, load_payload
from prmpnn_benchmark.geometry import build_safe_graph
from prmpnn_benchmark.prior import FrozenMPNNWrapper
from prmpnn_benchmark.tasks import make_design_masks, make_global_decode_ranks

config = yaml.safe_load((root/'configs/benchmark_minimal_bilateral.yaml').read_text())
modules = {name: globals()[name] for name in ('load_payload','backbone_from_payload','make_design_masks','make_global_decode_ranks','build_safe_graph','FrozenMPNNWrapper','interface_masks_from_payload','interface_contact_pairs_from_payload')}
device = torch.device('cuda:0')
pp, rp = priors.load(str(device))
checkpoint = torch.load(root/'runs/prmpnn_systematic4_1_causal_onehot_cache_seed20261128/last.pt', map_location=device, weights_only=False)
rows = _load_jsonl(root/'baselines/common/val.jsonl')
output = root/'artifacts/learning_gradients_val205.jsonl'
model = None
with output.open('w') as handle:
 for index, row in enumerate(rows):
  for side in ('protein','rna'):
   batch = _prepare(row, side+'_only', 'global', 'known_partner', side+'_first', 20261190+index, config, pp, rp, device, modules)
   if model is None:
    model = _load_minimal_model(root, config, batch, checkpoint, device)
    model.requires_grad_(True)
   inputs = {key: batch[key] for key in ('protein_prior_logits','rna_prior_logits','protein_decode','rna_decode','protein_struct','rna_struct','protein_tokens','rna_tokens','protein_visible','rna_visible','protein_rank','rna_rank','graph','protein_design','rna_design','protein_structure_only_logits','rna_structure_only_logits','protein_structure_only_decode','rna_structure_only_decode')}
   inputs.update(protein_fixed=batch['protein_visible'], rna_fixed=batch['rna_visible'])
   model.zero_grad(set_to_none=True)
   result = model(**inputs)
   design = batch[side+'_design'].bool()
   loss = torch.nn.functional.cross_entropy(result[side+'_logits'][design], batch[side+'_target'][design])
   loss.backward()
   gradients = {name: float(p.grad.norm()) if p.grad is not None else None for name,p in model.named_parameters()}
   tensors = {key: {'rms':float(value.detach().float().square().mean().sqrt()), 'max_abs':float(value.detach().abs().max())} for key,value in result.items() if key.startswith(side) and torch.is_tensor(value) and value.numel()}
   handle.write(json.dumps({'complex_id':batch['complex_id'],'side':side,'loss':float(loss.detach()),'gradients':gradients,'tensors':tensors,'split':'val','test_accessed':False})+'\n')
   handle.flush()
  print(json.dumps({'completed':index+1,'total':len(rows)}),flush=True)
