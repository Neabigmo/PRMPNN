"""Fetch only the public RCSB metadata or shortlisted biological assemblies."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

CACHE = Path("cache")


def download(url):
    return subprocess.run(["curl","-fsSL","--retry","2","--max-time","45",url],
                          check=True,stdout=subprocess.PIPE).stdout


def metadata():
    out = CACHE/"external"
    out.mkdir(parents=True,exist_ok=True)
    terms = [("rcsb_accession_info.initial_release_date","greater","2026-10-17"),
             ("rcsb_accession_info.initial_release_date","less","2026-12-18"),
             ("rcsb_entry_info.polymer_entity_count_protein","greater",0),
             ("rcsb_entry_info.polymer_entity_count_RNA","greater",0)]
    nodes = [dict(type="terminal",service="text",parameters=dict(attribute=a,operator=o,value=v))
             for a,o,v in terms]
    body = dict(query=dict(type="group",logical_operator="and",nodes=nodes),return_type="entry",
                request_options=dict(return_all_hits=True))
    inventory = CACHE/"external.json"
    if not inventory.exists():
        results = json.loads(download("https://search.rcsb.org/rcsbsearch/v2/query?json="+
                                      quote(json.dumps(body,separators=(",",":")))))
        inventory.write_text(json.dumps(results))
    results = json.loads(inventory.read_text())
    ids = [x["identifier"] for x in results["result_set"]]
    if len(set(ids)) != results["total_count"] or len(ids)!=len(set(ids)):
        raise ValueError("Incomplete or repeated search results")
    todo = [x for x in ids if not (out/(x+".json")).exists()]
    for i in range(0,len(todo),12):
        batch = todo[i:i+12]
        query = ("{entries(entry_ids:"+json.dumps(batch)+"){rcsb_id rcsb_accession_info{initial_release_date} "
                 "rcsb_entry_info{resolution_combined} polymer_entities{entity_poly{type pdbx_seq_one_letter_code_can}}}}")
        entries = json.loads(download("https://data.rcsb.org/graphql?query="+quote(query)))["data"]["entries"]
        if {e["rcsb_id"] for e in entries}!=set(batch):
            raise ValueError("Partial GraphQL response")
        for entry in entries:
            (out/(entry["rcsb_id"]+".json")).write_text(json.dumps(entry))
    print(len(ids),"metadata entries")


def assemblies():
    out = CACHE/"assemblies"
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path("results/audit/external_candidates.json").read_text())
    for cid, row in rows.items():
        if row["exclusions"]:
            continue
        dest = out/(cid+"-assembly1.cif.gz")
        if not dest.exists():
            for name in (cid,cid.lower()):
                for suffix in (".cif.gz",".cif"):
                    try:
                        blob = download("https://files.rcsb.org/download/"+name+"-assembly1"+suffix)
                    except subprocess.CalledProcessError:
                        continue
                    raw = gzip.decompress(blob) if suffix.endswith("gz") else blob
                    if raw.startswith(b"data_") and b"_atom_site." in raw:
                        dest.write_bytes(gzip.compress(raw))
                        break
                if dest.exists():
                    break
        if not dest.exists() or b"_atom_site." not in gzip.decompress(dest.read_bytes()):
            raise ValueError(f"Missing assembly {cid}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("metadata","assemblies"))
    args = parser.parse_args()
    (metadata if args.stage=="metadata" else assemblies)()

