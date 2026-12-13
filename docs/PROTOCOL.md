# Data and evaluation protocol

- Train-1641 fits adapters, conformer templates and feature scales. Val-205 selects architecture, branch epochs and refinement. Test-205 is unavailable until the final checkpoint is sealed.
- M1, M2 and M3 each train for six epochs. Epochs 2, 4 and 6 are evaluated on all 205 validation complexes. Whole models and independently selected branch assemblies are compared. M3 uses the unified trunk and compares refinement on/off.
- Global tasks include protein-only, RNA-only and joint random decoding. Interface tasks additionally include alternating and RNA-first joint decoding. This produces twelve polymer/condition combinations. Global evaluation uses one seed; interface evaluation uses three fixed seeds.
- Observed sidechain/base coordinates never enter the model. Native all-atom coordinates may be used only by a separate scoring-label generator for 4-Angstrom base-contact masks, after final sealing for Test. These labels do not supply model features.
- Within a complex, metrics average over seeds; reported gains then average over complexes. Confidence intervals bootstrap independent structural clusters. McNemar uses paired repair/regression counts from the first seed.
- All new-model paths use the same float16 context storage and float32 decoder computation. Historical reference reuse requires matching scoring masks, sites, seeds and prior predictions; otherwise external baselines are recomputed.
- Selection ranks mean interface gain across twelve conditions. When paired cluster uncertainty includes equality with the highest mean, prefer M3, then M2, then M1. Record whether RNA mean exceeds +0.934 pp and all six RNA gains are positive. Stop before Test for a statistically negative RNA aggregate, a nonpositive protein-interface aggregate, or a condition with gain below -3 pp and an upper confidence bound below zero.
- Formal Test, four external baseline families and six experiments all use the same sealed checkpoint. Test results never feed model selection.
- Shards use disjoint complex assignments and must cover the complete split before merging. Partial results are not final reports.
