"""Cross-domain interaction-constrained additive models for explainable risk screening."""
from .core import (
                   CrossDomainGA2M,
                   CrossViewResidualizer,
                   Decomposition,
                   InteractionScreener,
                   ResidualTarget,
                   decompose,
                   pair_warning_value,
)
from .evaluation import TemporalProtocol, paired_bootstrap, summarize

__version__ = "1.0.0"

__all__ = ["CrossDomainGA2M", "CrossViewResidualizer", "Decomposition", "InteractionScreener", "ResidualTarget",
           "TemporalProtocol", "decompose", "paired_bootstrap", "pair_warning_value", "summarize", "__version__"]
