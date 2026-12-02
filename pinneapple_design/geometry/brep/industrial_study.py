"""Orchestrate qualified CAD variants, CAE transfer, meshing and reference solves."""
from dataclasses import dataclass

from .constrained_parameters import generate_variant
from .semantic_mapping import map_faces
from .setup_transfer import transfer_setup


@dataclass
class StudyCase:
    parameters: dict
    status: str
    reason: str
    result: object = None

def run_study(designs, *, bounds, constraints, regenerate, verify_geometry, source_faces, describe_faces, setup, tolerance, mesh, verify_mesh, solve, verify_solution):
    cases=[]
    for values in designs:
        try:
            geometry,errors=generate_variant(values,bounds,constraints,regenerate,verify_geometry)
            if errors:
                cases.append(StudyCase(dict(values),"rejected","; ".join(errors)))
                continue
            mapping,_=map_faces(source_faces,describe_faces(geometry),tolerance=tolerance)
            settings=transfer_setup(setup,mapping)
            grid=mesh(geometry,settings)
            if verify_mesh(grid) is not True:
                cases.append(StudyCase(dict(values),"rejected","mesh verification"))
                continue
            result=solve(grid,settings)
            if verify_solution(result) is not True:
                cases.append(StudyCase(dict(values),"rejected","solution verification"))
                continue
            cases.append(StudyCase(dict(values),"approved","verified",result))
        except Exception as exc:
            cases.append(StudyCase(dict(values),"error",type(exc).__name__))
    return cases
