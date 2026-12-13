"""Assemble the formal benchmark, validation decisions and six completed experiments."""
import json
from pathlib import Path
from evaluation.make_report import render


def main(root):
    results=root/'results'
    load=lambda p:json.loads(p.read_text())
    formal=load(results/'benchmark/formal/test.json')
    validation=load(results/'benchmark/validation/comparisons.json')
    seal=load(root/'weights/prmpnn/prmpnn_final.selection.json')
    lines=['# PRMPNN final report','',f"Selected model: {seal.get('mode')}. Selection used Val-205 only.",
           f"RNA/protein target status recorded at sealing: {seal.get('target_met')}.",'',
           '## Complete Val-205 comparison','',
           '| Model | Mean of 12 interface gains (pp) | RNA mean (pp) | RNA cluster 95% CI | Target met |',
           '|---|---:|---:|---|---|']
    for c in validation['candidates']:
        lines.append(f"| {c['mode']} | {c['mean_12_pp']:+.3f} | {c['rna_mean']['mean_pp']:+.3f} | {c['rna_mean']['ci95_pp']} | {c['target_met']} |")
    for c in validation['candidates']:
        drift=max(abs(v.get('prior_drift_pp',0.)) for v in c['comparisons'].values())
        lines.append(f"Frozen-prior recovery drift from historical reference for {c['mode']}: maximum {drift:.4f} pp across conditions. Absolute model differences are retained in VAL_COMPARISON.json.")
    lines.extend(['',validation['selection_rule'],'','## Formal Test-205', '',render(formal)])
    def table(title,stats):
        lines.extend(['',f'## {title}','','| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |',
                      '|---|---:|---|---:|---:|---:|'])
        for name,regions in stats.items():
            r=regions.get('interface_5A')
            if r:
                name=name.replace('|',' / ')
                lines.append(f"| {name} | {r['delta_pp']:+.3f} | {r['ci95_pp']} | {r['repairs']} | {r['regressions']} | {r['complexes']} |")
    external=load(results/'baselines/external.json')
    for name,stats in external['models'].items(): table('External baseline '+name,stats)
    experiments={name:load(results/'experiments'/f'{name}.json') for name in (
        'ablation_study','biophysics_anatomy','robustness_pareto','specificity_decoys','alternating_hybrid','case_studies')}
    table('Ablation study',experiments['ablation_study']['summary'])
    table('Alternating hybrid baselines',experiments['alternating_hybrid']['summary'])
    bio=experiments['biophysics_anatomy']['records']
    lines.extend(['','## Biophysical anatomy','',f'Evaluated {len(bio)} complexes.'])
    for zone in ('base_readout_4A','stem','unpaired'):
        rows=[r['rna_regions'][zone] for r in bio if r['rna_regions'][zone]]
        if rows: lines.append(f"- {zone}: mean gain {sum(r['delta_pp'] for r in rows)/len(rows):+.3f} pp across {len(rows)} complexes.")
    for j,name in enumerate(('native','prior','PRMPNN')):
        negative=sum(sum(r['protein_composition'][j].get(aa,0) for aa in ('D','E')) for r in bio)
        pairs=sum(r['compatible_rna_pairs'][j] for r in bio)
        lines.append(f'- {name}: {negative} interface D/E residues; {pairs} compatible RNA pairs.')
    robust=experiments['robustness_pareto']
    lines.extend(['','## Noise robustness and temperature Pareto',''])
    for j,sigma in enumerate((0.,.15,.35,.6)):
        for i,side in enumerate(('protein','rna')):
            rows=[r['coordinate_noise'][j]['metrics'][i] for r in robust['records'] if r['coordinate_noise'][j]['metrics'][i]]
            if rows: lines.append(f"- Noise {sigma} A, {side}: mean gain {sum(r['delta_pp'] for r in rows)/len(rows):+.3f} pp, n={len(rows)}.")
    lines.extend(['','Pareto frontier (recovery and diversity are fractions):','```json',json.dumps(robust['temperature_pareto'],indent=2),'```'])
    decoys=experiments['specificity_decoys']
    lines.extend(['','## Decoy specificity','',f"Eligible complexes: {len(decoys['records'])}."])
    for key,wins in decoys['native_wins'].items(): lines.append(f'- Native likelihood exceeds {key} in {wins} complexes.')
    cases=experiments['case_studies']
    lines.extend(['','## Sequence repair cases','',cases['selection'], ''])
    for row in cases['records']: lines.append(f"- {row['complex_id']}: net repairs {row['net_repairs']}; complete site changes are in `results/experiments/case_studies.json`.")
    lines.extend(['','## Precision, storage and execution','',
        'All new-model evaluations use float16-stored frozen h/e contexts restored to float32. This numerical precision change is disclosed; historical predictions are not assumed bitwise equal.',
        'The existing Train/Val context cache was compacted from 64.78 GiB to 33.17 GiB, releasing 31.61 GiB. Train-1641 basic contexts require 32.41 GiB; the training memory budget is 35 GiB.',
        'The first M1 epoch includes checkpoint-resume maintenance; its logged final segment alone is not the complete epoch duration. The workflow reloads once after M2 to enable shared M3 refinement evaluation, so M3 initially rebuilds its RAM cache. M3 refinement on/off share one causal rollout with separate scoring. Later epoch timings below are measured training wall time and exclude validation.',''])
    for name in ('candidate_orthogonal','candidate_shared','candidate_iterative'):
        path=results/'benchmark/validation'/name/'train.log'
        for line in path.read_text().splitlines():
            try: row=json.loads(line)
            except ValueError: continue
            if 'train_seconds' in row:
                lines.append(f"- {name}, epoch {row['epoch']}: {row['train_seconds']:.2f} s; cached contexts {row['cache_count']}, cached GiB {row['cache_gib']:.2f}; cumulative cache misses {row['cache_misses']}.")
    (results/'benchmark/FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
