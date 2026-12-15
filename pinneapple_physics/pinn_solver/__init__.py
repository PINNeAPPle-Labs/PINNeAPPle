"""The PINN solver: the symbolic loss compiler, the domain-decomposition PINN and the stochastic PINN.

``DomainDecompositionPINN`` (exported here as itself, and under the deprecated name ``DoMINO``) splits a domain into
overlapping subdomains and penalises the disagreement between their networks -- D3M, Li, Xiang & Xu (arXiv:1909.12236).
It is **not** the GPU vendor's DoMINO (arXiv:2501.13350), the 3-D external-aerodynamics operator that lives in the reference operator framework and
reaches the library through :mod:`pinneapple_data.ashton.physicsnemo_models`; the two shared a name until #562 and the
docs of each one now say which is which.
"""
from .compiler import AdaptiveWeights, LossWeights, compile_problem
from .domino import DomainDecompositionPINN, DoMINO, Subdomain, SubdomainPINN
from .stochastic import (
    OPENFOAM_SYMM_TENSOR_PAIRS,
    CorrelatedLatentField,
    LatentConditionedModel,
    ensemble_forward,
    mean_covariance_loss,
    sample_latent,
)

__all__ = [
    "LossWeights",
    "AdaptiveWeights",
    "compile_problem",
    # Domain decomposition PINN (not the GPU vendor's DoMINO -- see the module docstring)
    "DomainDecompositionPINN",
    "Subdomain",
    "SubdomainPINN",
    "DoMINO",
    # Stochastic / latent-conditioned PINN
    "LatentConditionedModel",
    "sample_latent",
    "CorrelatedLatentField",
    "ensemble_forward",
    "mean_covariance_loss",
    "OPENFOAM_SYMM_TENSOR_PAIRS",
]
