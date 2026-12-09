# PRMPNN cross-interface learning: root-cause audit (2026-11-23)

## Status and scope

The 300-step `edge_residual_v1` checkpoint is **not a validated improvement**.
This note separates observations on Train from preliminary, paired Val free
generation. No Test record was accessed. The former `Val64` teacher-forced
promotion and the v1/v2 comparison must not be treated as evidence of a useful
free-running model: those validation masks used process-randomized Python
`hash()` seeds, and the two runs had different step-0 prior-correct counts.
The source has since been changed to `stable_seed`; this does **not** retroactively
repair the saved checkpoint-selection history.

```mermaid
flowchart LR
    A["Designable sites"] --> B["Safe 12 A graph"]
    B --> C["Protein 8 A / RNA 12 A active edges"]
    C --> D["Causally visible partner identity?"]
    D --> E["Edge features + identity -> mean-pooled message"]
    E --> F["Native-token CE + prior-correct KL"]
    F --> G["Same-history decisions"]
    G --> H["Free-running generation"]
    C -. "hard coverage ceiling" .-> G
    D -. "identity ablation" .-> G
    H -. "paired cluster-level recovery" .-> I["Val outcome"]
```

## Direct findings

1. **Eligibility mismatch was large.** The original Train400 accounting
   measured graph-edge coverage at 12 A, but the Protein head admits only
   edges within 8 A. Its 98,085 graph-covered / 506,782 design positions and
   57,865 prior-wrong covered positions are **not** the active head's counts.
   On the same 40 Train complexes under protein-only/global/known-partner,
   the active 8 A head covered 3,346 / 37,973 design sites; 2,205 were
   prior-wrong. Thus 2,205 / 37,973 = **5.81 percentage points** is the
   theoretical *micro* same-history improvement ceiling for a direct residual
   restricted to those sites, even assuming perfect repair and zero regression.
   This is not a bound on free-running downstream effects or other complexes.
   On **120 sampled Train components, one complex per component**, joint /
   global / partial-partner had 162,930 designed Protein sites: the 12 A
   graph covered 35,275 (including 20,770 prior-wrong), while the actual
   8 A head covered only 14,568 (including 9,536 prior-wrong). The active
   same-history micro ceiling was therefore **5.85pp**, versus a misleading
   **12.75pp** if 12 A graph edges were counted as model evidence. At the
   native full-atom evaluation interface, 11,986 / 14,976 Protein sites
   were within the active radius; 2,990 had no direct correction path.
   RNA's 12 A head was not affected by this radius discrepancy: among
   8,807 designed RNA sites, 5,788 were covered, 2,087 prior-wrong
   (micro ceiling 23.70pp on this Train subset). No such oracle assumes
   the model can actually identify or repair the errors.

2. **The learned head barely reads partner identity even where it is fully
   available.** On the same 40 Train complexes, hiding the fixed partner token
   while retaining safe geometry and target prior changed Protein target
   log-probability by mean +0.00013, RNA by -0.00003. The Protein repair and
   regression counts were 117/56 with known RNA versus 118/56 without
   identity; RNA was 6/12 versus 6/12. Substituting a different visible token
   altered the largest per-site residual component by mean 0.0048 logits for
   Protein and 0.0013 for RNA. Zeroing the edge geometry changed it by mean
   0.167 / 0.055 logits; this last intervention is *out-of-distribution* and
   measures sensitivity only, not a recovery gain. Nonzero one-hot input
   weights do not establish useful identity dependence.

3. **Correction quality is low at the active sites.** Protein known-partner,
   global: 2,205 prior-wrong and covered sites, 117 repaired and 342 changed
   to *another wrong amino acid* (56 prior-correct sites regressed). Median
   prior-to-native gap is 1.19 logits; median positive native-versus-prior
   residual is 0.072. RNA median required gap is 0.91 but the mean
   native-versus-prior correction is slightly negative. Stronger CE weighting
   in v2 produced more actions but also more regressions. The old v1/v2 Val64
   differences are not paired because of the seed bug; the matched Train
   audit, not the old validation ranking, supports this description.

4. **Free generation does not confirm the Val64 impression.** The first two
   complete evaluation seeds cover all 205 Val complexes for `global` tasks,
   with seeds paired within each complex and split-component bootstrap:

   | Condition (free generation) | Protein macro delta, pp (95% CI) | RNA macro delta, pp (95% CI) |
   | --- | ---: | ---: |
   | joint / partial / joint-random | +0.067 [-0.11, +0.19] | +0.096 [-0.67, +1.36] |
   | joint / partial / protein-first | -0.385 [-0.82, +0.11] | -0.685 [-1.57, +0.25] |
   | single-side / known partner | -0.389 [-0.82, +0.10] | -0.685 [-1.67, +0.33] |

   These are two fully matched seeds from an **incomplete three-seed full
   matrix**, not a frozen final selection. `interface_first` is a paired-beam
   task, while the `global` entries above are greedy autoregressive. For the
   edge residual evaluator, `interface_first` actually uses safe-geometry
   ranking: its old trace metadata incorrectly calls it `predicted`.

5. **Fitting native labels is not the same as learning transferable
   information.** A same-input, offset-logit linear positive control was fit
   on 80 Train split components and evaluated on 40 *other Train components*
   (one complex each, only safe covered sites; 200 fixed updates). Protein
   structural/prior features raised *fit* recovery by +25.70pp and adding
   partner identity by +28.13pp, but held-Train recovery was -1.43pp and
   -1.66pp versus the same frozen prior, respectively. RNA fit gains were
   +15.98pp/+23.99pp but held-Train gains were -4.01pp/-7.38pp.
   This high-dimensional control demonstrates that the data and labels can
   be memorized and that identity helps *fit*; it does **not** establish
   generalizable partner information. A predeclared compact counterpart,
   using the **same component split, fixed 200 updates and prior logits as
   an offset**, did better on held-Train *covered* sites:

   | Compact probe, held Train40 | Geometry/prior | Geometry/prior + identity |
   | --- | ---: | ---: |
   | Protein recovery delta vs prior | +3.18pp | +2.41pp |
   | Protein repairs / regressions | 344 / 202 | 362 / 244 |
   | RNA recovery delta vs prior | +0.54pp | -0.31pp |
   | RNA repairs / regressions | 55 / 58 | 83 / 112 |

   These numbers apply to selected **covered sites**, not overall design
   recovery. On this controlled Train split, safe geometry carries
   transferable signal, but extra identity features improve Train fit and
   worsen held-component decisions. This is evidence against using one-hot
   identity alone as the next complexity increase; it does not prove
   partner identity is fundamentally uninformative.

## Interpretation and distinct tests

The evidence supports **multiple bottlenecks**, not a single bad loss
coefficient: (i) the model cannot change most Protein design sites under its
active 8 A eligibility rule; (ii) where RNA is legally visible, v1 hardly
uses its identity; (iii) v1 changes many wrong residues toward a third wrong
choice; (iv) native teacher-forced decisions do not transfer automatically to
generated-history decoding; and (v) a flexible offset-logit classifier
overfits distinct Train components. None proves that all genuinely safe
protein-RNA information is unusable. Conversely, a purported near-10pp
result from another method must be aligned by split, mask, knowledge of
partner identities/full atoms, generation policy, recovery denominator, and
per-complex clustering before it can serve as a comparable target.

Two particularly discriminating next controls, *before* building another
head, are:

- **Active support:** repeat the Train accounting at the actual directional
  radii and quantify native-interface misses versus 12 A. If safe contacts
  and known-partner labels are available outside 8 A, redesign eligibility
  and message allocation, not just CE weights.
- **Incremental information:** compare geometry-only and legally visible
  identity using equal-capacity probes on Train-held components, and, for a
  truly *fixed* known partner only, test the existing leak-audited full-atom
  partner channel. That 80/40 Train-component test has now run: adding four
  pooled fixed-partner full-atom proximity groups did **not** improve held
  recovery (Protein geometry-only +3.08pp versus +3.18pp safe-only; RNA
  -1.41pp versus +0.54pp). Identity-plus-geometry versions were +1.84pp
  Protein and -0.20pp RNA. This rejects this *pooled encoding*, not the
  information content of legal fixed atoms. Never expose native
  sidechains/bases at design sites. See
  `artifacts/audit/probe_partner_full_atom_train_disjoint_20261123.json`.

No new full model or stable bilateral +10pp claim follows from this audit.

## Provenance

- Same-state input and action audit:
  `artifacts/audit/edge_information_train40_v1_input_ablation_20261123.json`;
  120-component radius/ceiling confirmation:
  `artifacts/audit/edge_information_train120_components_v1_20261123.json`;
  code `scripts/diagnose_edge_information_train.py`.
- Paired global Val prefix:
  `artifacts/audit/edge_generation_global_two_seeds_20261123.json`;
  code `scripts/report_edge_generation_stream.py`.
- Train-disjoint information probe:
  `artifacts/audit/probe_partner_information_train_disjoint_20261123.json`;
  compact control:
  `artifacts/audit/probe_partner_information_train_compact_disjoint_20261123.json`;
  code `scripts/probe_partner_information_train.py`.
- Fixed seed/accounting code: `scripts/train_edge_residual.py`,
  `scripts/audit_site_accounting.py`; fixed paired evaluator:
  `scripts/evaluate_prmpnn.py`. The running full-Val process loaded the
  **previous** evaluator source (`sha256
  5e52ff80ca11de7ec8e271b22867ecb9ee9019daa07af6567b50bdd3c465b633`).
  Its checkpoint and per-sequence traces remain unchanged; recompute
  seed-aware, component-aware comparisons from raw records rather than
  trusting its built-in `paired_comparisons`.
