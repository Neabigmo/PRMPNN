"""Coarse candidate chemical descriptors, NOT coordinates or energy labels.

All descriptors are deterministic functions of candidate type; they do not
provide new target information. Their only role is an inductive bias. Histidine
is its own titratable category, not assigned a fixed physiological charge.
"""
import torch
from .schema import AA, RNA


def protein_descriptors():
    groups = [set('KR'),set('DE'),set('H'),set('FWYH'),set('STNQ'),set('AVILMFWY'),
              set('G'),set('P'),set('C'),set('RKNQSTWHY'),set('DENQSTHY'),set('FWYR')]
    return torch.tensor([[float(a in group) for group in groups] for a in AA])


def rna_descriptors():
    # purine, pyrimidine, exocyclic amino, carbonyl, canonical pair with U,
    # canonical pair with G. Not hydrogen-bond geometry or protonation inference.
    groups = [set('AG'),set('CU'),set('ACG'),set('CGU'),set('A'),set('C')]
    return torch.tensor([[float(a in group) for group in groups] for a in RNA])
