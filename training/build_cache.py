"""Prepare conformers from fit representatives and cache frozen contexts lazily."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import shutil
import tempfile

import torch

from data_pipeline.splits import SplitManifests
from prmpnn.conformers import ConformerLibrary, build_conformer_library


def container_memory_bytes():
    """Detect the effective memory limit of the current container, or None.

    cgroup v2 writes "max" when unlimited; v1 writes a huge sentinel. Both are
    treated as no detectable limit, as is any unreadable path (e.g. Windows)."""
    for candidate in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(candidate).read_text().strip()
            if raw == "max":
                continue
            value = int(raw)
            # v1 unlimited is a huge sentinel near LONG_MAX; anything above 1 TiB
            # is not a real workload limit for this use.
            if 0 < value < (1 << 40):
                return value
        except (OSError, ValueError):
            continue
    return None


class EncodedContexts:
    def __init__(self, directory, priors, device):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Disk reuse is local to this encoder instance. A previous run may have
        # encoded different backbones or priors under the same complex ID.
        self.workspace = tempfile.TemporaryDirectory(dir=self.directory)
        self.directory = Path(self.workspace.name)
        self.priors = priors.protein, priors.rna
        self.device = device

    def get(self, structure, cached=True):
        pair = structure.protein, structure.rna
        path = self.directory / f"{structure.id}.pt"
        if cached and path.exists():
            stored = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            return move_static(move_static(stored,"cpu",compact=True), self.device, restore=True)
        contexts = tuple(w.encode(p, structure.id) for w, p in zip(self.priors, pair))
        if cached and shutil.disk_usage(self.directory).free >= 15 * 2**30:
            partial = path.with_suffix(".partial")
            torch.save(move_static(contexts,"cpu",compact=True), partial)
            partial.replace(path)
        return move_static(move_static(contexts,"cpu",compact=True),self.device,restore=True)


def fit_library(root, output, ids=None):
    if (output.parent / "prmpnn.pt").exists():
        raise FileExistsError("Do not replace the template of a published checkpoint")
    split = SplitManifests(root)
    by_id = split.components()
    groups = defaultdict(list)
    train = split.rows("train")
    ids = train if ids is None else ids
    if not ids or not set(ids) <= set(train):
        raise ValueError("Conformers must use only the current training set")
    for cid in ids:
        groups[by_id[cid]].append(cid)
    keys = sorted(groups)
    random.Random(20261125).shuffle(keys)
    fit = [split.path("train", min(groups[group])) for group in keys[:189]]
    result = build_conformer_library(torch.load(path, map_location="cpu", weights_only=False) for path in fit)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vars(result), output)
    print(f"Fit-only conformer library from {len(fit)} Train representatives: {output}", flush=True)


def load_library(path, device):
    return ConformerLibrary(**torch.load(path, map_location=device, weights_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("cache/training/conformers.pt"))
    cfg = parser.parse_args()
    fit_library(cfg.root, cfg.output)


def move_static(items, device, *, compact=False, restore=False):
    """Copy records without transient decoder state; quantize only frozen h/e."""
    from copy import copy
    def transfer(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {k: transfer(v) for k,v in value.items()}
        return value
    result=[]
    for item in items:
        holder=copy(item)
        vars(holder).pop("_static_decoder_cache",None)
        for name,value in vars(item).items():
            if name=="_static_decoder_cache":
                continue
            if isinstance(value,torch.Tensor):
                dtype=(torch.float16 if compact else torch.float32) if name in ("h","e") and (compact or restore) else value.dtype
                object.__setattr__(holder,name,value.to(device=device,dtype=dtype))
            elif isinstance(value,dict):
                object.__setattr__(holder,name,transfer(value))
            elif isinstance(value,torch.device):
                object.__setattr__(holder,name,torch.device(device))
        result.append(holder)
    return tuple(result)


class StaticInputs:
    def __init__(self, contexts, device, budget_gib=35):
        self.contexts,self.device=contexts,device
        self.structures,self.fields,self.encoded={},{},{}
        self.bytes=[0,0]
        self.limit=int(budget_gib*2**30)
        self.hits,self.misses=0,0

    def get(self,structure,model,*,reuse=True):
        cid=structure.id
        field=self.fields.get(cid)
        if field is None:
            field=model.fields(structure)
            stored=move_static(field,"cpu")
            size=self.size(stored)
            if reuse and sum(self.bytes)+size<=self.limit:
                self.fields[cid]=stored
                self.bytes[0]+=size
        else:
            field=move_static(field,self.device)
        encoded=self.encoded.get(cid)
        if encoded is None:
            self.misses+=1
            encoded=self.contexts.get(structure,cached=reuse)
            stored=move_static(encoded,"cpu",compact=True)
            size=self.size(stored)
            if reuse and sum(self.bytes)+size<=self.limit:
                self.encoded[cid]=stored
                self.bytes[1]+=size
        else:
            self.hits+=1
            encoded=move_static(encoded,self.device,restore=True)
        return encoded,field

    @staticmethod
    def size(items):
        def measure(v):
            if isinstance(v,torch.Tensor): return v.numel()*v.element_size()
            if isinstance(v,dict): return sum(measure(x) for x in v.values())
            return 0
        return sum(measure(vars(item)) for item in items)
