# User overrides to protocol package v1.2

These decisions supersede conflicting assumptions in the attached protocol.

1. The canonical project and model name is **PRMPNN**. `PRNAMPNN` is only the
   name of an existing physical compatibility directory and must not appear as
   the benchmark identity.
2. `ligandmpnn_retrained_same_data` and `na_mpnn_retrained_same_data` are
   excluded permanently from this benchmark because their earlier evaluation
   protocol is unclear. Their checkpoints, predictions, metrics, and reported
   rankings must not be consumed by training, evaluation, comparison, model
   selection, or publication tables.
3. The excluded directories may remain untouched as historical evidence. They
   are listed only in `deprecated_baselines.csv` with
   `EXCLUDED_USER_POLICY`; this listing does not make them active baselines.

Accordingly, the statements in D6/D8 and the package README that treat those
two retrained models as completed benchmark baselines are not operative.
