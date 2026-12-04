"""Studio entry point for existing LS-DYNA shell results."""
import json
from pathlib import Path

from pinneapple_simulation.external_solvers.lsdyna_viz import export_d3plot_shells
from pinneapple_veriphysics.lsdyna import verify_crash


def crash_postprocess(source: str, destination: str, histories_json: str, limits_json: str) -> dict:
    """Export transient crash geometry and an evidence report from local files.

    Run only on authorized local inputs. Histories must be aligned and use
    consistent units. The output remains unverified until independent validation.
    """
    histories = json.loads(Path(histories_json).read_text())
    limits = json.loads(Path(limits_json).read_text())
    evidence = verify_crash(histories, limits)
    pvd = export_d3plot_shells(source, destination)
    report = Path(destination) / "verification.json"
    report.write_text(json.dumps(evidence, indent=2))
    return {"vtk_collection": pvd, "verification_report": str(report),
            "validation": "UNVERIFIED"}
