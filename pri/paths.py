from pathlib import Path
PRI = Path(__file__).resolve().parents[1]
DATA = PRI / 'data'
RECORDS = DATA / 'complex_records'
COMPLEXES = DATA / 'complexes'
STRUCTURES = DATA / 'raw_structures'
PRIORS = PRI / 'weights' / 'priors'
REFERENCE = PRI / 'reference'
WORK = PRI / 'work'
SPLITS_JSON = DATA / 'splits.json'
FOLDS_JSON = DATA / 'folds.json'
