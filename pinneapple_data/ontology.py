"""Physical metadata independent of solver and learning architecture."""
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class PhysicalVariable(BaseModel):
    name: str
    quantity: str
    unit: str
    # SI base dimensions: mass, length, time, current, temperature, amount, luminous intensity
    dimensions: tuple[int, int, int, int, int, int, int]
    role: Literal["input", "output", "state", "parameter", "coordinate", "observable"]
    components: int = Field(default=1, ge=1)
    frame: str = ""
    location: Literal["node", "cell", "face", "global", "point"] = "global"

    def compatible(self, other: "PhysicalVariable") -> bool:
        """Exact compatibility; unit/frame conversion requires a separate explicit adapter."""
        return (self.quantity, self.unit, self.dimensions, self.components, self.frame, self.location) == (
            other.quantity, other.unit, other.dimensions, other.components, other.frame, other.location)


class PhysicalCondition(BaseModel):
    kind: Literal["dirichlet", "neumann", "robin", "periodic", "initial", "other"]
    variable: str
    region: str
    expression: str
    unit: str


class PhysicalEquation(BaseModel):
    name: str
    expression: str
    variables: list[str]
    operators: list[str] = Field(default_factory=list)
    residual_unit: str = ""


class PhysicalOntology(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    domain: str
    variables: list[PhysicalVariable]
    equations: list[PhysicalEquation] = Field(default_factory=list)
    conditions: list[PhysicalCondition] = Field(default_factory=list)
    geometry_ref: str = ""
    mesh_ref: str = ""
    coordinate_system: str = ""
    time_domain: tuple[float, float] | None = None
    materials: dict[str, dict[str, float | str]] = Field(default_factory=dict)
    constitutive_laws: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self):
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError("duplicate physical variable")
        referenced = {c.variable for c in self.conditions}
        referenced.update(v for e in self.equations for v in e.variables)
        if referenced - set(names):
            raise ValueError(f"undeclared variables: {sorted(referenced - set(names))}")
        if self.time_domain and self.time_domain[0] > self.time_domain[1]:
            raise ValueError("invalid time domain")
        return self
