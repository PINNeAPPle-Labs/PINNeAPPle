"""Append-only JSONL audit records and atomic JSON checkpoints for serial workflows."""
import json
import os
import tempfile
from pathlib import Path


def checkpoint(path,state):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(state,f,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def restore(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def append_event(path,event):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    line=json.dumps(event,allow_nan=False)
    with path.open("a",encoding="utf-8") as f:
        f.write(line+"\n")
        f.flush()
        os.fsync(f.fileno())
