"""The public walkthrough downloads must match the tested documentation blocks."""
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "program" / "walkthrough"


def test_walkthrough_assets_match_the_source():
    subprocess.run([sys.executable, str(ROOT / "scripts/program/walkthrough_assets.py"), "--check"],
                   cwd=ROOT, check=True)
    assert (GUIDE / "PINNeAPPle-walkthrough.pdf").read_bytes().startswith(b"%PDF-")
    with zipfile.ZipFile(GUIDE / "PINNeAPPle-walkthrough-code.zip") as bundle:
        scripts = sorted((GUIDE / "code").glob("*.py"))
        assert len(scripts) == 10
        assert sorted(bundle.namelist()) == [p.name for p in scripts]
        for p in scripts:
            assert bundle.read(p.name) == p.read_bytes()
            compile(p.read_bytes(), p.name, "exec")


def test_walkthrough_is_linked_from_the_entry_points():
    for name in ("README.md", "START_HERE.md", "GETTING_STARTED.md"):
        content = (ROOT / name).read_text()
        assert "docs/program/walkthrough/README.md" in content
        assert "docs/program/walkthrough/PINNeAPPle-walkthrough.pdf" in content
        assert "docs/program/walkthrough/PINNeAPPle-walkthrough-code.zip" in content
    assert "program/walkthrough/README.md" in (ROOT / "docs/index.md").read_text()
    assert "program/walkthrough/README.md" in (ROOT / "docs/SUMMARY.md").read_text()
