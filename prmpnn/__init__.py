"""PRMPNN protein–RNA inverse folding."""
from .model import PRMPNN
from .priors import PriorsBundle


def design_complex(*args, **kwargs):
    from .inference import design_complex as design
    return design(*args, **kwargs)


__all__ = ["PRMPNN", "PriorsBundle", "design_complex"]
