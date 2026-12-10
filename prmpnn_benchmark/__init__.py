"""Backwards-compatibility alias package.

Legacy pickles (feature caches, rollout caches) reference the pre-refactor
package name `prmpnn_benchmark` and pre-rename module names (deep_phys_v3/v4/v41/v42).
This shim makes those imports resolve to the refactored `prmpnn` package.
Do not use in new code — import `prmpnn` directly.
"""
import sys as _sys
import importlib as _il
import os as _os

import prmpnn as _p

# top-level alias
_sys.modules[__name__] = _p

# submodule aliases: every module in prmpnn/, plus legacy version names
_legacy = {
    "deep_phys_v3": "env_adapter",
    "deep_phys_v4": "phys_scorer",
    "deep_phys_v41": "rna_pairing",
    "deep_phys_v42": "model_final",
}
_pkg_dir = _os.path.dirname(_p.__file__)
for _f in _os.listdir(_pkg_dir):
    if _f.endswith(".py") and _f != "__init__.py":
        _n = _f[:-3]
        try:
            _sys.modules["prmpnn_benchmark." + _n] = _il.import_module("prmpnn." + _n)
        except Exception:
            pass
for _old, _new in _legacy.items():
    try:
        _m = _il.import_module("prmpnn." + _new)
        _sys.modules["prmpnn_benchmark." + _old] = _m
        _sys.modules["prmpnn." + _old] = _m
    except Exception:
        pass
