"""Structural dynamics: the mass-spring-damper as a component, in one degree of freedom and in a chain.

=============================  ===========================================================================
``MassSpringDamper``           one DOF: parameters, the closed-form free response, energy, residuals
``ChainSystem``                n DOF in series, proportional damping, modal superposition, localised damage
``NodeCoupling``               the junction between two elements: an entity in its own right
``Damage``                    a localised loss of stiffness (``element`` keeps ``1 - severity`` of its ``k``)
``Response``                   ``u``, ``v``, ``a`` on one grid, with the energy and the measured frequency
``IntegrationResult``          the same for several DOF (``n_t x n_dof``)
``rk4`` / ``newmark_beta``     the two numerical references, in general matrix form
``forward_pinn`` / ``inverse_pinn``  the learned response (``pp.solve``) and the learnt parameters (``InversePINN``),
                               both returning a ``Response`` the same verification reads
=============================  ===========================================================================

The point of the package is that every number has a reference to be measured against: the one-DOF response has a
closed form, the chain has modal superposition of those closed forms, and ``rk4`` and ``newmark_beta`` are two
independent numerical methods. A learned model is then compared with all of them, and
:mod:`pinneapple_veriphysics.structural_dynamics` turns those comparisons into a report -- it decides nothing on its
own, and it does not count the energy balance as independent evidence, because for this equation it is not.

References are in each module's docstring.
"""
from __future__ import annotations

from .mass_spring_damper import REGIMES, MassSpringDamper
from .multi_dof import ChainSystem, Damage, NodeCoupling
from .pinn import PINNFit, forward_pinn, inverse_pinn
from .response import Response
from .time_integration import IntegrationResult, newmark_beta, rk4

__all__ = ["REGIMES", "MassSpringDamper", "ChainSystem", "Damage", "NodeCoupling", "Response", "IntegrationResult", "rk4",
           "newmark_beta", "PINNFit", "forward_pinn", "inverse_pinn"]
