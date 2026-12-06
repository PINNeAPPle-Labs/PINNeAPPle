"""Phase 0 static source inventory. No repository code is imported or executed."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

def scan(root):
    root = Path(root).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])
    revision = git("rev-parse", "HEAD").decode().strip()
    files = git("ls-files", "-z").decode().split("\0")
    rows, errors = [], []
    for name in sorted(set(files)):
        if not name.endswith((".py", ".ipynb")):
            continue
        try:
            raw = (root / name).read_bytes()
            sources = [raw.decode("utf-8-sig")] if name.endswith(".py") else [
                "".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
            symbols = []
            for cell, source in enumerate(sources):
                try:
                    tree = ast.parse(source)
                except SyntaxError as exc:
                    errors.append({"path": name, "cell": cell, "error": str(exc)})
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        symbols.append({"name": node.name, "kind": type(node).__name__,
                                        "line": node.lineno, "cell": cell,
                                        "decorators": [ast.unparse(d) for d in node.decorator_list],
                                        "doc": (ast.get_docstring(node) or "").split("\n")[0]})
            rows.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(),
                         "symbols": symbols})
        except (OSError, UnicodeError, ValueError, KeyError) as exc:
            errors.append({"path": name, "error": str(exc)})
    return {"revision": revision, "dirty": bool(git("status", "--porcelain")),
            "files": rows, "errors": errors,
            "scope": "tracked Python and notebook source; semantic classification pending"}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(scan(args.root), indent=2), encoding="utf-8")
