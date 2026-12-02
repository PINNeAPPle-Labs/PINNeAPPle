"""Fail-closed orchestration of official FormaMech qualification."""
from pathlib import Path
import subprocess


def qualify_bundle(bundle, policy, output, *, backend="torch-fem",
                   executable="formamech", timeout=7200):
    """Qualify and verify the original bundle; never promote on failed exit."""
    bundle, policy, output = (Path(p).resolve() for p in (bundle, policy, output))
    if not bundle.is_dir() or not policy.is_file():
        raise ValueError("Bundle and explicit qualification policy required")
    if output.exists():
        raise FileExistsError(output)
    # The CLI policy flag must match the installed upstream version.
    # Use the upstream CLI for policy parsing, preserving its schema checks.
    help_text = subprocess.run([executable, "qualify", "run", "--help"],
                               capture_output=True, text=True, check=True,
                               timeout=timeout).stdout
    if "--policy" not in help_text:
        raise RuntimeError("Installed CLI does not expose --policy")
    subprocess.run([executable, "qualify", "run", str(bundle), "--policy",
                    str(policy), "--backend", backend, "--output", str(output)],
                   check=True, timeout=timeout)
    manifest = output / "qualification-manifest.json"
    if not manifest.is_file():
        raise RuntimeError("Qualification manifest missing")
    subprocess.run([executable, "qualify", "verify", str(bundle), "--manifest",
                    str(manifest), "--min-claim", "HOLDOUT_VERIFIED"],
                   check=True, timeout=timeout)
    return manifest


def predict_qualified(bundle, request, manifest, output, *,
                      executable="formamech", timeout=600):
    """Enforce holdout qualification before every CLI prediction."""
    subprocess.run([executable, "qualify", "verify", str(bundle), "--manifest",
                    str(manifest), "--min-claim", "HOLDOUT_VERIFIED"],
                   check=True, timeout=timeout)
    subprocess.run([executable, "predict", str(bundle), "--request", str(request),
                    "--require-qualified", "--qualification-manifest", str(manifest),
                    "--output", str(output)], check=True, timeout=timeout)
    return Path(output)
