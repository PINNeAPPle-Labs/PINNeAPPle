"""Multiphysics coupling (#1209): two physics participants through named interface fields, coupled one-way,
two-way partitioned (Gauss-Seidel with Aitken relaxation) or monolithically, checked against closed-form coupled
solutions (Joule-heated wire, bimetal strip, conjugate heat transfer in a channel).

The declarative layer (#2137) describes the same problem as a versioned document -- domains, materials, governing
equations, couplings, conditions and observables -- with every reference, unit and admissible coupling checked before
anything runs::

    from pinneapple_simulation.multiphysics.schema import from_yaml, example
    problem = from_yaml(open("conjugate_channel.yaml").read()).check()
    problem.participants()          # ("flow", "conduction"), ready for the coupling core above
"""
from .cases import CASES, CoupledCase, bimetal_strip, conjugate_channel, joule_wire
from .components import DIRECTIONS, Component, Connection, Port, PortMismatch, System
from .coupling import (
           CouplingNotConverged,
           Participant,
           convergence,
           coupling_strength,
           gauss_seidel,
           monolithic,
           one_way,
           recommend_strategy,
           require_converged,
)
from .schema import (
           COUPLINGS,
           EQUATIONS,
           FIELDS,
           SCHEMA,
           Coupling,
           Domain,
           Equation,
           Material,
           MultiphysicsProblem,
           Observable,
           SchemaError,
           UnsupportedCoupling,
           example,
           from_dict,
           from_json,
           from_yaml,
)
from .transfer import MEASURES, Transfer, check, transfer_1d, transfer_2d
from .workflow import multiphysics_workflow, residual_table

__all__ = ["CASES", "CoupledCase", "CouplingNotConverged", "Participant", "bimetal_strip", "conjugate_channel",
           "convergence", "coupling_strength", "gauss_seidel", "joule_wire", "monolithic", "multiphysics_workflow",
           "one_way", "recommend_strategy", "require_converged", "residual_table",
           # the conservative interface transfer
           "MEASURES", "Transfer", "check", "transfer_1d", "transfer_2d",
           # components that compose through typed ports, each with its own evidence (#program 27)
           "DIRECTIONS", "Connection", "Component", "Port", "PortMismatch", "System",
           # the declarative schema (#2137)
           "COUPLINGS", "EQUATIONS", "FIELDS", "SCHEMA", "Coupling", "Domain", "Equation", "Material",
           "MultiphysicsProblem", "Observable", "SchemaError", "UnsupportedCoupling", "example",
           "from_dict", "from_json", "from_yaml"]
