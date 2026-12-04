import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser(description="Fetch only the 500 canonical cases from the authors CC0 mirror.")
p.add_argument("output", type=Path)
r = p.parse_args().output
r.mkdir(exist_ok=True, parents=True)
base="https://huggingface.co/datasets/UARK-NED3/ColdPlate-CFD-2000sims/resolve/58911fc77390a70a6c71da0612e02b4976976283/1_Dataset/"
def fetch(f):
    p=r/f
    if p.exists():
        return
    q=p.with_suffix(p.suffix+".tmp")
    subprocess.run(["curl","-fsSL","--max-time","40","--retry","2",base+f,"-o",str(q)],check=True)
    q.replace(p)
files=["model_setup.json"]+[f"sim_{i:04}.npz" for i in [*range(1,101),*range(1601,2001)]]
with ThreadPoolExecutor(max_workers=16) as e:
    for k,_ in enumerate(e.map(fetch,files),1):
        if k%100==0 or k==len(files):
            print("Download",k,"/",len(files),flush=True)
