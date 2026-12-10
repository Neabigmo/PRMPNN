import os
from pathlib import Path

PRI = Path(os.environ.get('PRMPNN_PRI_ROOT', '/root/autodl-tmp/pri'))
DATA = PRI / 'data'
RECORDS = DATA / 'complex_records'
COMPLEXES = DATA / 'complexes'
STRUCTURES = DATA / 'structures/raw'
PRIORS = PRI / 'priors'
REFERENCE = PRI / 'reference'
WORK = PRI / 'work'
SPLITS_JSON = DATA / 'splits.json'
FOLDS_JSON = DATA / 'folds.json'
