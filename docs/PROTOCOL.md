# Benchmark and fairness protocol

## Populations

The released split has 1,641 training complexes in 249 components, 205 validation complexes in 65 components and 205 benchmark complexes in 73 components. Component identifiers are disjoint. Direct chain searches found cross-split similarities even with different component IDs. Report those matches and the secondary exclusions separately. Preserve the original primary population.

Use only training examples for fitting parameters, calibrating feature scales and building templates. A template fit uses at most 189 training component representatives. Calibration uses up to 32 training complexes. For the nested study both use only the current subset. Select weights on validation. Earlier models have already used Test-205. Its results are retrospective and repeated use may have influenced development. The checkpoint selection record documents one run and does not establish project-wide blindness.

## Fixed and hidden information

The protein atom slots are N, CA, C and O. The virtual CB derives from the backbone. The RNA slots contain 12 sugar and phosphate atoms. Template atoms represent candidates. Native side chains and bases serve as training observations and scoring labels, never as hidden-site input coordinates.

Global joint design hides both sequences. Single-side design fixes the other sequence. Interface design uses a geometric proxy and also fixes off-mask sequence positions. The 5 Å endpoint is the intersection of the task mask with a native heavy-atom contact label. The historical RNA 4 Å endpoint uses RNA atom names outside the backbone list and OP3, and all protein atoms. It can include hydrogens. Removing H and D changes 58 of 205 validation masks. Report this endpoint separately from heavy-only external labels. Both masks are for scoring. Use the audited manifest for 5 Å scoring even where legacy payload labels use 6 Å.

## Orders and estimators

Global tasks have one order. Interface joint-random has three orders. Each deterministic interface policy runs once. The same tasks, ranks and scoring masks apply to all comparable methods. LigandMPNN predicts protein only. The retrained LigandMPNN archive documents complete non-protein context during training. Matched examples do not establish matched training inputs.

Average order-specific recovery within complex, then average over eligible complexes. Report coverage for each endpoint. Repair and regression counts pool distinct predictions, with first-seed counts reported separately. The first-seed McNemar test is descriptive and ignores within-complex dependence. Pointwise 95% intervals use 2,000 component resamples with the complex-weighted estimator. For the twelve 5 Å comparisons, use two-sided component sign randomization with 50,000 draws under sign symmetry and Holm adjustment across the family. This sensitivity analysis was added after seeing the historical results.

## Study controls

Each fraction, including 100%, uses the same validation joint-random selection protocol. The 100% point is an independent matched training run. The control suppresses partner inputs at calibration, fitting and scoring while retaining task masks, ranks and single-chain priors. Geometric design masks encode interface location. The control changes the active set and loss weighting, so its contrast does not isolate a causal percentage. Inference interventions describe a fitted model and do not estimate the result of independently training a smaller architecture.

Decoy scores use designed native-interface positions only. Cross-complex donors come from another component. Temperature and noise comparisons use paired complexes. A Pareto comparison requires checking both diversity and recovery. Base-pair integrity requires paired transitions on the same proxy pairs. Counts of total compatible pairs cannot establish individual pair retention.

## Supplemental external cohort

Use the separate external manifest only after selection. No external structures may enter calibration, training, early stopping or choice of inference settings. Report individual effects and component-level variation alongside the aggregate. Do not pool this small temporal cohort with Test-205. Neither historical nor temporal filtering certifies the training provenance of upstream priors.
