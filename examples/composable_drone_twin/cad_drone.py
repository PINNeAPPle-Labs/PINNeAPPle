"""Parametric engineering concept CAD in mm; not manufacturing-certified."""
from pathlib import Path
import cadquery as cq
import math
def build(out="artifacts/cad"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assembly=cq.Assembly(name="quadcopter")
    def add(name,shape,color,loc=(0,0,0),angle=0):
        assembly.add(shape,name=name,color=cq.Color(*color),loc=cq.Location(cq.Vector(*loc),cq.Vector(0,0,1),angle))
        cq.exporters.export(shape,str(out/(name+".step")))
        cq.exporters.export(shape,str(out/(name+".stl")),tolerance=.1,angularTolerance=.1)
    plate=cq.Workplane("XY").rect(150,190).extrude(3).edges("|Z").fillet(8)
    plate=plate.faces(">Z").workplane().pushPoints([(60,75),(-60,75),(60,-75),(-60,-75)]).hole(4)
    add("lower_plate",plate,(.15,.17,.2))
    add("upper_plate",plate,(.15,.17,.2),(0,0,42))
    add("battery",cq.Workplane("XY").box(95,145,32).edges("|Z").fillet(4),(.85,.55,.1),(0,0,23))
    add("controller",cq.Workplane("XY").box(55,55,2),(.05,.5,.25),(0,0,48))
    for i,(x,y) in enumerate([(230,230),(-230,230),(-230,-230),(230,-230)]):
        angle=math.degrees(math.atan2(y,x))
        arm=cq.Workplane("XY").box(325,24,8).edges("|Z").fillet(3)
        add(f"arm_{i}",arm,(.12,.14,.16),(x/2,y/2,5),angle)
        motor=cq.Workplane("XY").circle(23).extrude(28).faces(">Z").workplane().hole(5)
        add(f"motor_{i}",motor,(.6,.65,.7),(x,y,10))
        add(f"esc_{i}",cq.Workplane("XY").box(42,20,6),(.1,.3,.2),(x*.6,y*.6,14),angle)
        # Lofted blade concept with spanwise taper and twist; not a measured airfoil.
        blade=(cq.Workplane("YZ",origin=(12,0,0)).ellipse(10,2).workplane(offset=60).transformed(rotate=(0,0,12)).ellipse(14,2).workplane(offset=75).transformed(rotate=(0,0,-8)).ellipse(3,0.8).loft(combine=True))
        prop=blade.union(blade.rotate((0,0,0),(0,0,1),180)).union(cq.Workplane("XY").circle(15).extrude(5))
        if i%2: prop=prop.mirror("XZ")
        add(f"propeller_{i}",prop,(.1,.45,.65),(x,y,40))
    assembly.save(str(out/"drone.step"))
    assembly.save(str(out/"drone.glb"))
if __name__=="__main__":build()
