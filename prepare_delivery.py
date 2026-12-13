"""Verify completed assets and build the lightweight handoff."""
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys


EXPERIMENTS = ("ablation_study","biophysics_anatomy","robustness_pareto","specificity_decoys",
               "alternating_hybrid","case_studies")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, document):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(document,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main(root, stage, output):
    results=root/"results"
    bench=results/"benchmark"
    weights=root/"weights/prmpnn"
    lock=load(weights/"prmpnn_final.selection.json")
    checkpoint=weights/"prmpnn_final.pt"
    expected_sha=lock["sha256"]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=expected_sha:
        raise ValueError("formal checkpoint differs from evaluation lock")
    test=load(bench/"formal/test.json")
    if test["split"]!="test" or test["source_count"]!=205 or len(test["summary"])!=12:
        raise ValueError("formal evaluation is incomplete")
    external=load(results/"baselines/external.json")
    if len(external["models"])<4:
        raise ValueError("incomplete external baselines")
    for name in EXPERIMENTS:
        experiment=load(results/"experiments"/f"{name}.json")
        if experiment["split"]!="test" or Path(experiment["checkpoint"]).resolve()!=checkpoint.resolve():
            raise ValueError(f"inconsistent experiment checkpoint: {name}")
    if "[100%]" not in (bench/"formal/final_tests.log").read_text():
        raise ValueError("missing test pass")
    output.mkdir(parents=True,exist_ok=True)
    for name in ("prmpnn","training","data_pipeline","evaluation","experiments","tests","configs"):
        shutil.copytree(stage/name,output/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__",".pytest_cache"))
    (output/"docs").mkdir(exist_ok=True)
    for name in ("ARCHITECTURE.md","PROTOCOL.md"):
        shutil.copy2(stage/"docs"/name,output/"docs"/name)
    for name in (".gitignore","README.md","LICENSE","pyproject.toml","run_validation.sh","run_formal.sh","finalize_validation.py","prepare_delivery.py","promote_workspace.sh"):
        shutil.copy2(stage/name,output/name)
    runner=output/"run_validation.sh"
    runner.write_text(runner.read_text().replace('cd /root/autodl-tmp/PRMPNN/experiments_archive/next_workspace','cd "$(dirname "${BASH_SOURCE[0]}")"'))
    (output/"baselines").mkdir(exist_ok=True)
    for name in ("causal_rollout.py","safe_rollout.py"):
        shutil.copy2(root/"baselines"/name,output/"baselines"/name)
    shutil.copytree(root/"pri",output/"pri",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__",".pytest_cache"))
    dest=output/"weights/prmpnn"
    dest.mkdir(parents=True,exist_ok=True)
    for name in ("conformers.pt","prmpnn_final.pt","prmpnn_final.selection.json"):
        shutil.copy2(weights/name,dest/name)
    split_dest=output/"data/splits"
    split_dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(root/"data/splits/component_manifest.csv",split_dest/"component_manifest.csv")
    with (root/"data/splits/interface_manifest.csv").open("rb") as src, \
            gzip.open(split_dest/"interface_manifest.csv.gz","wb") as dst:
        shutil.copyfileobj(src,dst)
    for split in ("train","val","test"):
        manifest=root/"baselines/common"/f"{split}.jsonl"
        rows=[{"complex_id":json.loads(line)["complex_id"]} for line in manifest.read_text().splitlines() if line]
        with (split_dest/manifest.name).open("w",encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row)+"\n")
    for split in ("val","test"):
        shutil.copy2(root/"cache/scoring"/f"{split}_base_readout_4A.json",split_dest/f"{split}_base_readout_4A.json")
    out_results=output/"results"
    for dirname in ("benchmark","baselines","experiments"):
        (out_results/dirname).mkdir(parents=True,exist_ok=True)
    for name in ("reference_val_global.json","reference_val_interface.json"):
        shutil.copy2(bench/name,out_results/"benchmark"/name)
    shutil.copy2(bench/"FINAL_REPORT.md",out_results/"benchmark/FINAL_REPORT.md")
    shutil.copy2(results/"baselines/external.json",out_results/"baselines/external.json")
    dump(out_results/"benchmark/TEST_SUMMARY.json",{k:test[k] for k in ("split","summary","source_count","skipped")})
    shutil.copy2(bench/"validation/comparisons.json",out_results/"benchmark/VAL_COMPARISON.json")
    for name in EXPERIMENTS:
        shutil.copy2(results/"experiments"/f"{name}.json",out_results/"experiments"/f"{name}.json")
    dump(dest/"training_summary.json",{"validation":lock,"candidate_count":3,"train_complexes":1641,
                                    "atom_policy":"safe_only","generated_utc":datetime.now(timezone.utc).isoformat()})
    print(f"Verified delivery staged in {output}")


if __name__=="__main__":
    main(*(Path(arg) for arg in sys.argv[1:4]))
