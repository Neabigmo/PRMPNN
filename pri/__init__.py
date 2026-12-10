"""pri: leakage-safe protein-RNA inverse folding.

Data flow: structure records -> frozen priors (hidden+base+order) ->
interface geometry -> PartnerPrior (masked bilateral, trained in-pipeline
per fold) -> per-preset logits -> chain-identity map -> evaluation.
"""
