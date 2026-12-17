# Temporal supplement

The file manifest.jsonl lists biological assembly 1 for the retained entries. No predictions were used to choose entries. The original raw collection is dated 2026-10-17. The RCSB query included entries released after that date through 2026-12-17 with both protein and RNA entities. Release date is a database property, not a guarantee of unseen homologs.

## Selection

The RCSB search returned 164 entries. Exclude entries present in the local collection. Compare proteins against the reference FASTA and all canonical entity sequences from the 2,051 split assemblies. Use MMseqs2 with 30% identity, 80% coverage on both sequences, alignment mode 3, sensitivity 7.5 and k=5. Compare RNA by global unit-cost edit distance divided by the longer length, including short and low-complexity sequences. Reject identity of at least 80%. Exclude unverified protein self-hits. Repeat checks on the resolved assembly chains of 14 shortlisted entries. Include canonical training and validation RNA in the last comparison. Where a retained candidate shares a component with a rejected resolved assembly, exclude the whole component.

Eight assemblies in six components remain. Three RNA residues across 13FK and 9T3B lack C1' coordinates. The observation masks preserve those gaps. Do not infer missing coordinates from native identity. Report design coverage and a sensitivity analysis excluding both entries. The initial CIF screen was cross-checked against the 205 canonical test payloads. None of the eight retained entries matched a test RNA chain at the specified threshold. See results/audit/canonical_sensitivity.json. The historical protein FASTA omits chains shorter than 20 residues. Upstream pretraining overlap remains unknown.

## Reproduction

Run from the repository root with the audit extras installed. The public sources are the [RCSB search service](https://search.rcsb.org/), [RCSB data service](https://data.rcsb.org/) and [biological assembly files](https://files.rcsb.org/). Use the recorded release window. Metadata revisions may change current service responses.

1. Fetch metadata with `python -m data_pipeline.fetch_external metadata`. Use `python -m data_pipeline.external_screen RAW_CIF_ROOT` and `python -m data_pipeline.resolved_audit RAW_CIF_ROOT` with the original tiered CIF collection.
2. Run `python -m data_pipeline.audit_payloads COMPLEX_ROOT` with the canonical train and val folders. This reads no benchmark payloads.
3. In cache/, concatenate queries.fasta and reference.fasta into all.fa. Combine heldout.fasta (validation and benchmark entries of protein_chains.fasta) with queries.fasta into audit.fa. Run the following search with a fresh temporary directory.

```sh
mmseqs easy-search audit.fa all.fa aligned.tsv TMP_DIR --threads 2 -s 7.5 --alignment-mode 3 -k 5 --min-seq-id 0.30 -c 0.8 --cov-mode 0 --max-seqs 20000 --format-output query,target,fident,qcov,tcov
```

4. From the repository root run `python -m data_pipeline.screen_overlap`, `python -m data_pipeline.fetch_external assemblies` and `python -m data_pipeline.prepare_external`. These steps create the shortlist and the local candidate inputs.
5. Repeat the search with external_resolved.fa as query and the concatenation of external_resolved.fa and all.fa as target. Save observed_hits.tsv in cache/. Run `python -m data_pipeline.external_manifest` from the repository root. Audit exclusions are in results/audit/. Only manifest members are read by the external evaluation loader.

The supplemental inputs are separate from the primary data. Use a complete selected checkpoint and run all methods with identical tasks, ranks and scoring masks. Keep the assessment separate from validation, training and the historical benchmark.
