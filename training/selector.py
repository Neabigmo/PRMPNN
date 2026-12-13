from collections import defaultdict
from pathlib import Path
import json

from data_pipeline.splits import SplitManifests
from evaluation.metrics import summary


def merge(paths, root, split="val", checkpoint=None):
    manifests=SplitManifests(root, checkpoint if split=="test" else None)
    files=[json.loads(Path(path).read_text()) for path in paths]
    if not files:
        raise ValueError("no evaluation shards")
    n=files[0]["source"][1]
    expected=manifests.rows(split)
    indices=set()
    rows=[]
    keys=set()
    for obj in files:
        idx,count=obj["source"]
        if count!=n or idx in indices or obj["checkpoint"]!=str(checkpoint) or obj["split"]!=split:
            raise ValueError("inconsistent source, split or checkpoint across shards")
        if obj["cids"]!=expected[idx::n]:
            raise ValueError("invalid shard assignment")
        assigned=set(obj["cids"])
        indices.add(idx)
        for row in obj["records"]:
            key=tuple(row[field] for field in ("complex_id","condition","region","seed"))
            if key in keys or key[0] not in assigned:
                raise ValueError("duplicate or misplaced record")
            keys.add(key)
            rows.append(row)
    if indices!=set(range(n)):
        raise ValueError("missing evaluation shards")
    return {"split":split,"checkpoint":str(checkpoint),"records":rows,
            "summary":summary(rows,manifests.components()),"source_count":len(expected),
            "diagnostics":[row for obj in files for row in obj.get("diagnostics",[])],
            "skipped":sum(obj["skip"] for obj in files)}


def validation_score(stats):
    by_side=defaultdict(list)
    for condition,rows in stats.items():
        if "interface_5A" in rows:
            by_side[condition.split("/")[-1]].append(rows["interface_5A"])
    if not all(by_side.values()) or set(by_side)!={"rna","protein"}:
        raise ValueError("missing validation sides")
    average = lambda rows: sum(row["delta_pp"] for row in rows) / len(rows)
    rna=by_side["rna"]
    significant_losses=sum(row["ci95_pp"][1]<0 for row in rna)
    net_positives=sum(row["delta_pp"]>0 and row["repairs"]>row["regressions"] for row in rna)
    return (-significant_losses, net_positives, (average(rna)+average(by_side["protein"]))/2)



def branch_scores(stats):
    protein=[v["interface_5A"] for k,v in stats.items()
             if k.startswith("interface_region|") and k.endswith("/protein") and "interface_5A" in v]
    if not protein:
        raise ValueError("missing protein interface conditions")
    rna=[v["interface_5A"] for k,v in stats.items() if k.endswith("/rna") and "interface_5A" in v]
    if not rna:
        raise ValueError("missing RNA interface conditions")
    return {"protein":(sum(r["delta_pp"] for r in protein)/len(protein),),
            "rna":(sum(r["delta_pp"]>0 for r in rna),sum(r["delta_pp"] for r in rna)/len(rna))}

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Merge complete shards or rank candidates on Val-205.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shards", nargs="+", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.compare:
        if args.split != "val":
            parser.error("selection requires Val-205")
        candidates = []
        for path in args.compare:
            data = json.loads(path.read_text())
            if data["split"] != "val" or data["source_count"] != 205:
                raise ValueError(f"incomplete validation data: {path}")
            candidates.append({"checkpoint":data["checkpoint"],"evaluation":str(path),
                               "score":validation_score(data["summary"])})
        result = {"split": "val", "ranked": sorted(candidates, key=lambda item: item["score"], reverse=True)}
    else:
        if not args.shards or not args.checkpoint:
            parser.error("merge requires --checkpoint and --shards")
        result = merge(args.shards,args.root,args.split,args.checkpoint)
    partial = args.output.with_suffix(".partial")
    partial.write_text(json.dumps(result,indent=2))
    partial.replace(args.output)


if __name__=="__main__":
    main()
