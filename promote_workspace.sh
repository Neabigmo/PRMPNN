#!/usr/bin/env bash
set -Eeuo pipefail
p=/root/autodl-tmp/PRMPNN
stage="$p/experiments_archive/next_workspace"
[ -s "$p/results/benchmark/FINAL_REPORT.md" ]
[ -s "$p/experiments_archive/final_delivery/results/benchmark/TEST_SUMMARY.json" ]
[ -s "$p/experiments_archive/final_delivery/weights/prmpnn/prmpnn_final.selection.json" ]
/root/miniconda3/bin/python - <<'PY'
from pathlib import Path
import shutil
root=Path('/root/autodl-tmp/PRMPNN')
stage=root/'experiments_archive/next_workspace'
former=root/'experiments_archive/previous_workspace'
if former.exists(): raise RuntimeError('workspace already promoted or archive exists')
code=('prmpnn','training','data_pipeline','evaluation','experiments','tests','configs','docs','README.md','LICENSE','.gitignore','pyproject.toml','run_validation.sh','run_formal.sh','finalize_validation.py','prepare_delivery.py','promote_workspace.sh')
for name in code:
    if not (stage/name).exists(): raise FileNotFoundError(stage/name)
former.mkdir()
for name in code:
    existing=root/name
    if existing.exists() or existing.is_symlink(): existing.rename(former/name)
    (stage/name).rename(existing)
keep=set(code)|{'data','weights','cache','results','experiments_archive','baselines','pri','.git'}
for path in list(root.iterdir()):
    if path.name not in keep: path.rename(former/path.name)
archive=former/'candidate_weights';archive.mkdir()
for path in (root/'weights/prmpnn').glob('candidate_*'): path.rename(archive/path.name)
shutil.copy2(root/'experiments_archive/final_delivery/weights/prmpnn/training_summary.json',root/'weights/prmpnn/training_summary.json')
for split in ('train','val','test'):
    path=root/'data/splits'/f'{split}.jsonl'
    if not path.exists(): path.symlink_to(f'../../baselines/common/{split}.jsonl')
stage.rename(former/'staging_helpers')
legacy=Path('/root/autodl-tmp/pri/experiments/PRMPNN')
if legacy.resolve()!=root: raise RuntimeError('legacy compatibility link is broken')
script=root/'run_validation.sh'
s=script.read_text().replace('cd /root/autodl-tmp/PRMPNN/experiments_archive/next_workspace','cd "$(dirname "${BASH_SOURCE[0]}")"')
script.write_text(s)
print('Canonical workspace promoted without copying structural datasets',flush=True)
PY
cd "$p"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/root/miniconda3/bin/python -X utf8 -m pytest -q -p no:cacheprovider tests/ > results/benchmark/formal/promoted_tests.log 2>&1
printf 'Canonical workspace tests passed\n'
