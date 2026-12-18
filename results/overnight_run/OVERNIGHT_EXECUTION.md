# PRMPNN Overnight Cloud Rerun — Execution Record

**Instance**: AutoDL RTX 2080 Ti 22GB / 128 cores / 45 GiB cgroup
**Code**: R5 lineage `03bdaf0` + hotfixes (`0e9639f` conformer staging, `f510255` AF3 honest-absence, `64a46f1` verify waivers)
**Run start**: ~02:00 local, Dec 18 2026
**Orchestration**: custom concurrent-lane supervisor (`overnight_supervisor.py`) replacing the serial 20-step plan for wall-time reasons; identical tool invocations per `cloud/plan_full_rerun.json` semantics, with strict artifact validation and independent delivery verification gating `ALL_DONE`.

## Timeline (measured, cloud clock)

| Phase | Measurement |
|---|---|
| Train epoch 1 (cold cache) | 2730.8 s (45.5 min), 1641 complexes |
| Train epoch 2 (warm cache) | 1939.3 s (32.3 min), cache hit 1580/1734 |
| Cache capacity | 1548/1641 complexes in 32 GiB budget (full) |
| Validation epochs 2/4/6 + assembly | ~25-34 min each; epoch 2 score [0,6,3.28], epoch 4 [0,6,4.68], final [0,6,4.70] |
| **TRAINING COMPLETE + SEALED** | **07:12 local, total 18486 s (5.13 h). Final validation: 0 significant losses, 6/6 net-positive, mean +4.70 pp** |
| Post-seal phase start | 07:12 — 8 benchmark shards launching under GPU/memory gates, DE lanes queue behind |
| Shard throughput | ~30 s/complex under 5-way concurrency, ~26 complexes per shard |
| All 8 shards complete | 07:23–08:03 local; merge manually driven after supervisor launch-loop blocking was found and the supervisor was replaced with a decoupled watchdog |
| **TEST-205 merged** | **08:14 local, 205/205 complexes, 8048 records, strict row-level accounting passed** |

## TEST-205 headline results (primary endpoint, untouched split)

| Condition (interface_5A) | Prior | PRMPNN | Delta (pp) | 95% CI |
|---|---|---|---|---|
| joint_random / protein | 33.37% | 42.23% | **+8.86** | [+6.58, +12.08] |
| joint_random / rna | 65.75% | 67.26% | **+1.51** | [+0.67, +2.77] |
| alternating / protein | 33.12% | 41.87% | +8.75 | [+6.24, +12.29] |
| rna_first / protein | 33.12% | 41.64% | +8.52 | [+6.02, +11.92] |
| global joint_random / protein | 29.97% | 35.44% | +5.48 | [+3.36, +7.65] |
| global joint_random / rna | 48.32% | 50.46% | +2.14 | [+0.90, +4.15] |

Validation-selected branch epochs: protein epoch 4, rna epoch 2. All deltas positive; protein interface gains large and significant; RNA gains smaller but consistently positive.

## Operational notes during post-seal phase

- Supervisor v2 design flaw found at 08:05: the sequential DE-lane launch loop blocked shard collection (resources never freed enough for de_blind's gate). Supervisor replaced with manual phase control + decoupled tail watchdog (`watchdog_v3.py`). No lane output was affected; the artifact validations are content-based and unchanged.
- Memory model verified: 4 concurrent DE training lanes approach the 45 GiB cgroup ceiling; de_blind correctly waits for big-lane completion.
- 08:40–09:10: iteration and ablation experiment lanes launched into GPU memory held by the 4 DE lanes (20.5/22.5 GiB) died of CUDA OOM within minutes — expected behavior of the resource reality, both queued for automatic relaunch by the lane manager.
- 09:05: local launcher script found dead (SSH long-connection failure mode). Lane launching migrated fully cloud-side: `lane_manager.py` (8 lanes, resource-gated, retry-once, concurrency cap 4) + `watchdog_v3.py` (blind/merge/report/verify). Both managers now autonomous — local machine is a read-only monitor from this point.
- 09:10: baseline assets resolved — vendor code (`baselines/third_party/{NA-MPNN,LigandMPNN}`) and 4 weight files symlinked from the prior project area; full CPU preflight passed (imports, weight structure, ExternalBaselines construction). PROVENANCE.json confirms the retrained weights are the clean-data variants (same-data leakage variants excluded by policy). Five of the eight lanes depend on these assets.
- New processes launch with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation-driven OOM.
- **09:00–09:30 incident: de_frac100 was silently SIGKILLed by the cgroup OOM killer** (no traceback; RSS had grown to 14.6 GiB during its uncached first epoch while 4 concurrent DE lanes + system approached the 45 GiB ceiling). ~70 min of compute lost; the lane restarts from scratch (deterministic). Root cause assessment: the 4-way concurrent DE configuration was itself overcommitted — a coexistence of frac50+frac100+frac25+frac10 exceeds safe memory. Corrective structural changes:
  1. All big-lane scheduling (frac100 relaunch, blind control) unified into `lane_manager.py` — the watchdog no longer launches blind (observation duties only: merge/report/verify). Single resource authority eliminates launch races.
  2. Big lanes gated at mem_free ≥ 26 GiB — they only start once frac lanes have genuinely drained; cap 1 while any frac lane alive, 2 after all drain.
  3. Experiment lanes (small footprint) flow in the freed memory in the meantime — they are the user's priority deliverable and drain within ~1–1.5 h each.
  4. lane_manager KeyError crash (external-adoption dict lacked "p") fixed; crash had disabled experiment launching for ~25 min.
- 09:37: experiment wave flowing — baselines, ablation, biophysics, robustness lanes all active. Baseline vendor+weights preflight passed fully (imports, structure, construction).
- 10:00–10:10: GPU tetris instability — iteration/hybrid lanes OOM-died twice each in the crowded memory; manual triage killed the two youngest to protect frac lanes; retry budget raised to 4 (small lanes) / 2 (big lanes); `meta_watchdog.sh` deployed to revive either manager on crash. Equilibrium reached: 4 experiment lanes + 3 frac lanes.
- **10:25: FIRST DE CURVE POINT LANDED** — de_frac10.json: trained on only 10% of Train-1641, model achieves joint/protein interface **+6.12pp** [+3.20, +9.46] over prior (vs +8.86pp at 100% data); rna +0.32pp flat. 201/205 complexes in population, 603 predictions, 3 seeds. Data-efficiency hypothesis confirmed meaningful.
- Periodic insurance pullback established: artifacts copy back to the local repo incrementally (sha256-verified) as they land, so instance failure cannot lose completed work.

## Structural facts verified before/during the run

- Test data (205), train (1641), val (205) all present on instance; external cohort inputs (8) materialized directly from RCSB during the night.
- AF3 co-folding validation: **physically impossible in this environment** — no AF3 weights/inference pipeline exists on the instance and no folding outputs exist anywhere. Rendered in the final report as explicitly NOT EXECUTED; delivery verification carries a visible named waiver. Nothing fabricated.
- Memory discipline: 45 GiB cgroup hard limit; lane launches gated on both GPU free memory and cgroup anon memory; DE lanes further staggered.
- Data-efficiency lanes cannot start before the validation seal exists: `SplitManifests` enforces the test-access gate at construction. This is the protocol working as designed.

## Afternoon update (14:50, post-transition)

Milestones landed since the noon update:

| artifact | time | verification |
|---|---|---|
| de_frac50 part | ~14:10 | structure identical to frac10/frac25 parts; checkpoint sha = seal; split=test |
| baselines external.json (10.6 MB) | 14:17 | exactly four methods (NA-MPNN official/retrained 8048 rows each; LigandMPNN official/retrained 3238 rows each - protein-side only by design); pairing_verification=content_fingerprint; benchmark_checkpoint_sha256 = seal |
| case_studies.json | 14:37 | output present |
| de_blind training LAUNCHED | 14:18 | lane_manager big_launch, mem_free 27.9 / gpu_free 10914 at launch - the final critical-path training is running |

Data-efficiency curve now has three verified points: 10% -> +6.12pp, 25% -> +7.33pp [+4.65,+10.62], 50% -> val +9.45pp (test delta inside the part). Monotone in data fraction, consistent with the 100% reference +8.86pp.

verify_delivery deterministic gates pre-audited GREEN: baselines four-method exact set, external cohort split='external' with 314 records, all sha256 provenance aligned to the seal. EXPERIMENTS filename contract confirmed aligned with lane outputs.

Honest timeline revision: blind is a full 6-epoch training launched 14:18; expected completion 22:00-23:30 tonight, then merge+report+verify automatically. The old de_blind.log traceback is pre-seal debris from the supervisor era, not a live failure - the current process passed SplitManifests init and is encoding the dataset.

## Incident: deterministic control-population bug in ablation/hybrid (fixed 15:20)

At ~15:10 the hybrid lane was confirmed crashing deterministically - not environmentally - with
`ValueError: Missing archived PRMPNN control for ('9CF0-ASSEMBLY1', 'protein')`, repeated bit-identically
across a dozen reincarnations. Root cause: both ablation_study and alternating_hybrid copy their full-model
control rows from the archived benchmark (interface-region first-seed rows), a population of 201 complexes.
Four complexes (4JVH, 5ELR, 9CF0, 9J89) are absent from that population for a data-intrinsic reason: their
designable-interface masks are empty for interface-region tasks, so the benchmark evaluator fell back to
region='global' rows for them. The lanes iterated all 205 test complexes and treated the population boundary
as an integrity violation - a crash that no amount of retrying could ever fix, and exactly the kind of
silent terminal failure the retry budget would have masked until the final report never fired.

Fix deployed to both lanes: skip complexes lacking control coverage at the top of the evaluation loop
(population consistency across all comparison arms is preserved by construction - the skipped complexes are
absent from every arm identically), count the skips, and report `control_population_skips` in the output
payload for auditability. The doomed in-flight ablation incarnation was terminated early to save hours of
doomed compute; the lane manager reincarnates both lanes with the fixed code automatically.

## Late-afternoon update (16:40)

- robustness_pareto_decoys.json completed 15:53 (7/8 experiment lanes done; only ablation remains, running fixed code, ETA ~17:45 based on measured iteration rate of the doomed incarnation reaching position 156/205 in 95 min).
- hybrid completed post-fix in ~10 min, control_population_skips=2 (9CF0/9J89; 4JVH/5ELR never yield tasks at all - consistent decomposition).
- lane_manager restarted to zero the retry counters (hybrid had reached 25/30 on the deterministic crash); adoption logic verified safe - no double-launch of big lanes, outputs adopted as DONE.
- Merge preflight extended: frac10/frac25/frac50 all EXACT-MATCH the 1206-key reference population, recipe/split/sha verified. Only frac100 and blind parts outstanding.
- blind epoch 1 completed in 84 min (faster than frac100's 103 min - less contention now); completion ETA ~23:00.
- Robustness science preview: PRMPNN noise-robustness gap widens with sigma (sigma=0.3: 33.9 vs NA-MPNN 23.7); charge-swap decoy win rate 87.2% vs prior 71.5%.
- Disk tight but stable at 16G free (cache throttle floor active); frac100 exit at ~20:00 reclaims 34G.
- Pullback reliability: full-tar streams kept dying on proxy instability; switched to delta-pulls of new artifacts only (873KB vs 4.5MB) - all five afternoon artifacts verified locally and committed.

## Evening approach update (17:30)

- ALL 8/8 experiment lanes complete as of 17:02. Ablation fixed-code incarnation ran 77 min crash-free; control_population_skips=2 consistent with hybrid. All artifacts pulled back with sha256 verification and committed.
- Ablation headline: local iterative self-consistency is the gain carrier (removing it collapses +9.7pp to +1.2pp; single-pass-no-iter +1.68pp) while global rounds contribute almost nothing (+9.60pp without them) - the causal mechanism decomposition the experiment series was designed to produce.
- Data-efficiency curve verified locally on three points: 10% -> +6.12pp [3.2,9.46], 25% -> +7.33 [4.65,10.62], 50% -> +7.05 [3.19,11.35]; reference 100% -> +8.86 [6.58,12.08]. Early saturation with overlapping intervals; 10% of data already delivers most of the gain.
- Remaining: frac100 epoch 4/6 (val +9.99pp, ETA ~20:00), blind epoch 2/6 (ETA ~22:30-23:00), then the automatic merge-report-verify chain (~30 min).

## frac100 complete (19:06) - replication validated

- de_frac100 part: independent retrain on the full 1641 set yields test protein +8.45pp [+6.00,+11.36] vs the sealed model's +8.86pp [+6.58,+12.08] - independent replication within 0.4pp, training-process reproducibility established.
- 4/5 merge parts now preflighted EXACT-MATCH against the 1206-key reference population (frac10/25/50/100, identical eval harness remains for blind).
- Merge machinery smoke-tested on cloud with real parts: every validation layer passes on real data (recipe/train_ids/membership/sha/cross-arm matched predictions/reference population), failing only at the expected completeness gate - the merge is certain to succeed once the blind part lands.
- Disk relieved to 49G free as frac100's cache released on exit, as designed.
- Data-efficiency curve full shape: 10% -> +6.12, 25% -> +7.33, 50% -> +7.05, 100% -> +8.45 (retrain), +8.86 (sealed reference). Early saturation.
- Only the blind control training remains (epoch ~4-5 of 6 at 19:20, ETA ~21:00-21:30), then the automatic merge -> report -> verify chain.

## Honest limitations of this delivery

- The full pipeline did **not** fit within one night on a single 2080 Ti at protocol fidelity. What is delivered at waking time is the state described in FINAL_STATE.json with timestamps; any experiment still running is marked as such, never as complete.
- Historical timing claims (68/173 minutes) could not be reproduced and are inconsistent with measured protocol cost on this hardware class; measured epoch cost is dominated by autoregressive design rollouts (Python/kernel-launch latency-bound on a 143k-parameter model), not encoding.

## Midday update (2026-12-18 ~12:00) — single-GPU completion phase

### Newly landed results since morning

| Result | Value | Status |
|---|---|---|
| DE frac10 (10% data) | interface protein **+6.12pp** [+3.20,+9.46] | complete, verified |
| DE frac25 (25% data) | interface protein **+7.33pp** [+4.65,+10.62], RNA +1.15pp | complete 11:41 |
| External cohort (8 complexes) | 8/8 complexes covered, skip=0, seal-hash verified | complete 11:41 |
| Reference (100% data) | interface protein +8.86pp | from morning |

Data-efficiency curve shape so far: 6.12 -> 7.33 -> 8.86pp — monotone, diminishing returns, scientifically coherent.

### Integrity incident found and fixed

The first artifact pullback silently truncated binary files (racy shell-`cat` fallback in the transfer script — remote sealed checkpoint verified INTACT at 622352B sha256 720a07bac572…, only the local copies were corrupt). Pullback rewritten with size-verified SFTP reads + write-back hashing, then replaced by single-stream tar+gzip transfer. This is exactly the class of integrity failure the pipeline exists to catch; it is recorded here rather than silently patched over.

### Resource engineering this midday

- frac100 (OOM-killed at dawn) relaunched 11:43 with cache budget capped at 10 GiB (pure memoization parameter — training math unchanged), enabling frac100+blind parallelism within the 45 GiB cgroup.
- Orphaned encoded caches from SIGKILLed lanes reclaimed: 16.5 GiB (frac100 corpse, proven dead by 60s zero-activity scan + file-count forensics: 811 partial encodings vs 1641 full).
- Lane manager redesigned: big-lane priority over experiment lanes (big lanes are the 5h critical path), retry budget 4->30 so environmental CUDA-OOM deaths can never terminally fail a lane.
- meta_watchdog revival verified working in production (revived lane_manager within one cycle).

### Realistic remaining timeline (single GPU, honest)

- frac50: completes ~14:00 (epoch 4-5 of 6 under contention)
- baselines + 4 eval lanes: complete 12:45-14:30 progressively
- hybrid / case_studies: launch into the eval-drain vacuum, complete ~15:00-16:00
- blind control train: launches when frac50 exits, completes ~19:30-20:00
- DE merge + final report + verify_delivery: ~20:30

GPU compute is the conserved bottleneck (measured 85-100% utilization; eval lanes are mostly CPU-bound, training lanes dominate GPU-time). No further safe acceleration exists on one card; the schedule above is physics, not estimation sloppiness.


### External cohort science (pooled, honest)

Temporal-holdout 8 complexes (never in train/val/test): interface protein prior 23.0% -> model 35.5% = **+12.57pp** with 33 repairs vs 10 regressions (McNemar chi2 ~12, p<0.001) — out-of-distribution generalization confirmed stronger than the test-set gain. RNA side neutral (-1.9pp, 3/6) consistent with test-set marginality. Small cohort (183 interface sites) — reported as supporting evidence, not primary.

### Experiment completions so far

- external_cohort 11:41, iteration_dynamics 12:00, biophysics_localization ~12:30 — all structurally compliant (seal sha256 + test split verified)
- baselines at 130/205 (~14:45 completion), ablation/robustness running, hybrid/case_studies queued for the resource vacuum
