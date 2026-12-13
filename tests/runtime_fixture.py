from pathlib import Path

import torch

from data_pipeline.structures import read_complex
from data_pipeline.tasks import task_for
from prmpnn import PRMPNN, PriorsBundle
from prmpnn.conformers import ConformerLibrary
from prmpnn.model import ModelOptions

ROOT = Path(__file__).resolve().parents[1]


def runtime(device="cpu", options=ModelOptions()):
    sample = read_complex(ROOT/"data/complexes/train/2RSK-ASSEMBLY1.pt").to(device)
    lib = ConformerLibrary(**torch.load(ROOT/"weights/prmpnn/conformers.pt", weights_only=True))
    model = PRMPNN(lib, options).to(device)
    priors = PriorsBundle.load(device)
    task = task_for(sample,"global","joint","alternating",32)
    return sample, task, model, priors
