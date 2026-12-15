"""Run untrusted CAD scripts only in an explicitly configured local OCI sandbox.
The caller must provision a trusted, digest-pinned image containing CadQuery.
Containers are not a substitute for a hardened VM for hostile workloads.
"""
import re
import subprocess
import tempfile
import uuid
from pathlib import Path


def run_script(source, destination, *, image, runtime="docker", timeout=90):
    if runtime not in ("docker","podman"):
        raise ValueError("unsupported runtime")
    if not re.fullmatch(r"[a-zA-Z0-9./:_-]+@sha256:[a-f0-9]{64}",image):
        raise ValueError("trusted digest-pinned image required")
    if len(source.encode())>200000:
        raise ValueError("script too large")
    name="pinneapple-cad-"+uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        script=Path(tmp)/"script.py"
        script.write_text(source,encoding="utf-8")
        script.chmod(0o444)
        cmd=[runtime,"run","--name",name,"--pull=never","--network=none",
             "--read-only","--cap-drop=ALL","--security-opt=no-new-privileges",
             "--user=65534:65534","--memory=2g","--memory-swap=2g","--cpus=2",
             "--pids-limit=64","--ulimit","fsize=67108864:67108864",
             "--tmpfs","/tmp:rw,noexec,nosuid,nodev,size=128m",
             "--mount",f"type=bind,src={script},dst=/script.py,readonly",
             "--workdir","/tmp","--entrypoint","python",image,"-I","-c","import time; time.sleep(3600)"]
        try:
            # Script must write /tmp/result.step. No writable host mounts.
            with open(Path(tmp)/"log","wb") as _log:
                # Docker logging disabled; discard untrusted stdout/stderr.
                subprocess.run(cmd[:2]+["-d","--log-driver=none"]+cmd[2:],stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,timeout=timeout,check=True)
            subprocess.run([runtime,"exec",name,"python","-I","/script.py"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=timeout,check=True)
            target=Path(tmp)/"result.step"
            subprocess.run([runtime,"cp",name+":/tmp/result.step",str(target)],
                           timeout=15,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if target.is_symlink() or not target.is_file() or not 0<target.stat().st_size<=64*1024*1024:
                raise ValueError("invalid output artifact")
            data=target.read_bytes()
            if not data.startswith(b"ISO-10303-21;"):
                raise ValueError("not ASCII STEP")
            Path(destination).write_bytes(data)
        finally:
            subprocess.run([runtime,"rm","-f",name],timeout=15,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return destination
