"""Physical metadata independent of solver and learning architecture."""
from typing import Literal
from pydantic import BaseModel, Field, model_validator
from .physical_units import parse_unit, convert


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

    @model_validator(mode="after")
    def check_dimensions(self):
        u = parse_unit(self.unit)
        l, m, t, k, a, n = u.dim
        if self.dimensions != (m, l, t, a, k, n, 0):
            raise ValueError("unit and declared dimensions disagree")
        return self

    def convert_to(self, values, other: "PhysicalVariable", *, difference: bool = False):
        if (self.quantity, self.dimensions, self.components, self.frame, self.location) != (
                other.quantity, other.dimensions, other.components, other.frame, other.location):
            raise ValueError("incompatible physical semantics")
        if parse_unit(self.unit).gauge != parse_unit(other.unit).gauge:
            raise ValueError("gauge conversion requires reference pressure")
        return convert(values, self.unit, other.unit, difference=difference)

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


def bundle_semantics(bundle, declarations: dict[str, PhysicalVariable]):
    """Validate explicit semantic declarations against the existing bundle manifest.

    Missing declarations are errors, not inferred physical quantities.
    """
    system = bundle.manifest.physical_system()
    fields = {f.name: f for f in system.fields}
    if set(declarations) != set(fields):
        raise ValueError("semantic declarations must cover exactly the system fields")
    for name, variable in declarations.items():
        field = fields[name]
        if variable.name != name or variable.unit != field.unit:
            raise ValueError(f"{name}: semantic declaration disagrees with field")
        if variable.components != max(1, len(field.components)):
            raise ValueError(f"{name}: component count mismatch")
    return system, declarations


def operator_dimensions(operator: str, *dimensions: tuple[int, ...]) -> tuple[int, ...]:
    """Dimension algebra for explicitly declared operators; no expression execution."""
    if not dimensions or any(len(d) != 7 for d in dimensions):
        raise ValueError("expected seven SI dimensions per operand")
    a = dimensions[0]
    if operator in ("add", "subtract", "equal"):
        if len(dimensions) < 2 or any(d != a for d in dimensions):
            raise ValueError("dimensionally inconsistent operands")
        return a
    if operator == "multiply":
        return tuple(sum(x) for x in zip(*dimensions))
    if operator == "divide" and len(dimensions) == 2:
        return tuple(x-y for x,y in zip(*dimensions))
    if operator in ("gradient", "divergence", "laplacian", "dt") and len(dimensions) == 1:
        index = 2 if operator == "dt" else 1
        return tuple(x - (2 if operator == "laplacian" else 1) if i == index else x
                     for i,x in enumerate(a))
    raise ValueError("unsupported operator or arity")


def semantic_evidence(bundle, declarations):
    """Contract-compatible evidence; metadata checks do not certify physical predictions."""
    from pinneapple_data.contracts import CheckRecord
    try:
        bundle_semantics(bundle, declarations)
    except (ValueError, TypeError, KeyError) as exc:
        return CheckRecord(name="physical_semantics", status="FAIL", value=str(exc))
    return CheckRecord(name="physical_semantics", status="PASS",
                       value="explicit field metadata matches bundle",
                       detail="Metadata only; PDE residual and conservation not evaluated.")
