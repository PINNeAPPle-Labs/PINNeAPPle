"""Train only from approved industrial study results, then independently qualify."""
from dataclasses import dataclass


@dataclass
class StudyModel:
    model: object
    approved: bool
    training_cases: int

def train_study(cases,encode,train,qualify,*,minimum_cases=2):
    if minimum_cases<1:
        raise ValueError("positive minimum required")
    data=tuple(encode(c.parameters,c.result) for c in cases if c.status=="approved")
    if len(data)<minimum_cases:
        return StudyModel(None,False,len(data))
    model=train(data)
    approved=qualify(model) is True
    return StudyModel(model if approved else None,approved,len(data))
