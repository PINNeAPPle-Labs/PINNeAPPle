"""Host-attested evidence metadata. Never infer independence from a hash."""
import math
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PhysicalSource:
    digest: str
    producer: str
    version: str
    quantity: str
    unit: str
    domain: str
    origin: str
    dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{64}", self.digest):
            raise ValueError("invalid artifact digest")
        if any(not isinstance(x,str) or not x.strip() for x in
               (self.producer,self.version,self.quantity,self.unit,self.domain,self.origin)):
            raise ValueError("complete source metadata required")

class EvidenceLedger:
    """Only trusted host code may attest sources; no agent-facing registration tool."""
    def __init__(self, registry):
        self.registry = registry
        self.sources = {}

    def attest(self, source):
        if not self.registry.verify_lineage(source.digest):
            raise ValueError("invalid artifact integrity")
        if source.digest in self.sources:
            raise ValueError("source already attested")
        if any(d not in self.sources for d in source.dependencies):
            raise ValueError("unknown dependency")
        self.sources[source.digest] = source

    def ancestry(self, digest):
        source = self.sources[digest]
        result = {digest}
        for dep in source.dependencies:
            result.update(self.ancestry(dep))
        return result

    def comparison(self, prediction, reference, *, code, value, tolerance, policy):
        a,b = self.sources[prediction], self.sources[reference]
        if not math.isfinite(value) or not math.isfinite(tolerance) or min(value,tolerance)<0:
            raise ValueError("finite nonnegative error and tolerance required")
        compatible = (a.quantity,a.unit,a.domain)==(b.quantity,b.unit,b.domain)
        independent = a.origin != b.origin and not (self.ancestry(prediction)&self.ancestry(reference))
        return {"code":code, "status": ("pass" if value<=tolerance else "fail") if compatible and independent else "unknown",
                "prediction":prediction,"reference":reference,"quantity":a.quantity,"unit":a.unit,
                "domain":a.domain,"policy":policy,"value":value,"threshold":tolerance,
                "independent_attestation":independent,"compatible":compatible}

    def manifest(self):
        return [asdict(s) for s in self.sources.values()]
