"""Stream only the cropped 15 m/s u/v/layout members of the authors' public ZIP."""
import argparse
import re
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import unpack_from

URL="https://zenodo.org/api/records/15809637/files/data.zip/content"
SIZE=2469905451


def get_range(a,b):
    q=subprocess.run(["curl","-fsSL","--retry","2","--max-time","35","-H",f"Range: bytes={a}-{b}","-D","/dev/stderr",URL],capture_output=True,check=True)
    expected=f"content-range: bytes {a}-{b}/{SIZE}".encode()
    if len(q.stdout)!=b-a+1 or expected not in q.stderr.lower():
        raise ValueError("origin returned unexpected byte range")
    return q.stdout


def manifest():
    tail=get_range(SIZE-65536,SIZE-1)
    pos=tail.rfind(b"PK\x05\x06")
    _,disk,cdir_disk,entries,count,size,start,comment=unpack_from("<4s4H2IH",tail,pos)
    if disk or cdir_disk or entries!=count or comment or start+size!=SIZE-22:
        raise ValueError("unsupported ZIP structure")
    center=get_range(start,start+size-1)
    at=0
    cases={}
    for _ in range(count):
        h=unpack_from("<4s6H3I5H2I",center,at)
        if h[0]!=b"PK\x01\x02":
            raise ValueError("invalid ZIP central header")
        n,ex,cm=h[10:13]
        name=center[at+46:at+46+n].decode()
        f=re.fullmatch(r"data/speed_15\.0_(\d+)(u_flow|v_flow|_layout_pixels|_layout)\.npy",name)
        if f:
            cases.setdefault(int(f[1]),{})[f[2]]=(h[16],h[8],h[9],h[7],h[4],name)
        at+=46+n+ex+cm
    if at!=len(center) or any(len(w)!=4 for w in cases.values()):
        raise ValueError("incomplete ZIP central directory")
    return cases


def case_fetch(root,case,files):
    suffixes={"u_flow":"u","v_flow":"v","_layout_pixels":"pixels","_layout":"layout"}
    expected=[root/f"{case:03d}_{suffixes[k]}.npy" for k in files]
    if all(p.exists() for p in expected):
        return
    lo=min(x[0] for x in files.values())
    last=max(files.values())
    # The fixed archive packs each case contiguously. Room for the last local header.
    hi=last[0]+last[1]+4096
    if hi-lo>6_000_000:
        raise ValueError("noncontiguous case exceeds configured range budget")
    blob=get_range(lo,hi)
    for k,(offset,packed,raw,crc,comp,name) in files.items():
        i=offset-lo
        h=unpack_from("<4s5H3I2H",blob,i)
        n,ex=h[-2:]
        if h[0]!=b"PK\x03\x04" or blob[i+30:i+30+n].decode()!=name:
            raise ValueError("ZIP member identity mismatch")
        s=blob[i+30+n+ex:i+30+n+ex+packed]
        w=zlib.decompress(s,-15) if comp==8 else s if comp==0 else None
        if w is None or len(w)!=raw or zlib.crc32(w)!=crc:
            raise ValueError("ZIP member failed size / CRC check")
        p=root/f"{case:03d}_{suffixes[k]}.npy"
        tmp=p.with_suffix(".tmp")
        tmp.write_bytes(w)
        tmp.replace(p)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--ids",nargs="+",type=int)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases=manifest()
    ids=args.ids if args.ids else sorted(cases)
    print(f"{len(cases)} archived layouts; fetching {len(ids)} cases",flush=True)
    def get(i): case_fetch(args.out,i,cases[i])
    with ThreadPoolExecutor(max_workers=12) as e:
        for n,_ in enumerate(e.map(get,ids),1):
            if n%16==0 or n==len(ids):
                print(f"{n} / {len(ids)}",flush=True)


if __name__=="__main__":
    main()
