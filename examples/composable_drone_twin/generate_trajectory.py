import json
from pathlib import Path
from flight6dof import Flight
def main():
    f=Flight(); f.omega=f.hover_command(); frames=[]
    for i in range(2000):
        c=f.hover_command()
        if 400<=i<450: c[0]*=.95
        s=f.step(c,wind=(.2,0,0))
        if i%4==0: frames.append(dict(t=i*.005,**s))
    out=Path("artifacts");out.mkdir(exist_ok=True)
    (out/"trajectory.json").write_text(json.dumps({"coordinate_system":"world Z up, quaternion xyzw","frames":frames}))
if __name__=="__main__":main()
