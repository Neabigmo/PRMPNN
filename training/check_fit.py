"""Check nested training-only template fits without writing any release weights."""
import json
from pathlib import Path
import sys

from data_pipeline.splits import SplitManifests
from experiments.data_efficiency import nested_cluster_subsets
from training.build_cache import fit_library, load_library


def main(root):
    output = Path("cache/fit_audit")
    manifests = SplitManifests(root)
    results = {}
    for fraction, ids in nested_cluster_subsets(manifests, (.1, .25, .5, 1.)).items():
        library = output / str(fraction) / "conformers.pt"
        fit_library(root, library, ids)
        value = load_library(library, "cpu")
        if not all(t.isfinite().all() for t in vars(value).values()):
            raise ValueError("Nonfinite template values")
        results[fraction] = dict(train_size=len(ids), protein_counts=value.p_mask.sum(-1).tolist(),
                                 rna_counts=value.r_mask.sum(-1).tolist(),
                                 ser_og_props=value.p_props[15,1].tolist())
        Path("results/audit/canonical_templates.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

