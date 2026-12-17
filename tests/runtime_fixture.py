from pathlib import Path

import torch

from data_pipeline.structures import read_complex
from data_pipeline.tasks import task_for
from prmpnn import PRMPNN, PriorsBundle
from prmpnn.conformers import ConformerLibrary
from prmpnn.model import ModelOptions

ROOT = Path(__file__).resolve().parents[1]


def runtime(device="cpu", options=ModelOptions()):
    import pytest
    complex_path = ROOT/"data/complexes/train/2RSK-ASSEMBLY1.pt"
    if not complex_path.exists():
        pytest.skip("structure caches are gitignored and only materialized on the training host")
    sample = read_complex(complex_path).to(device)
    lib = ConformerLibrary(**torch.load(ROOT/"archive/historical/weights/prmpnn/conformers.pt", weights_only=True))
    model = PRMPNN(lib, options).to(device)
    priors = PriorsBundle.load(device)
    task = task_for(sample,"global","joint","alternating",32)
    return sample, task, model, priors
