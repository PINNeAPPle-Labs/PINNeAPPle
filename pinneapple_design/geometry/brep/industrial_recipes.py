"""Parametric CAD families. SI inputs, CadQuery millimetre geometry."""
import math
from dataclasses import dataclass


def positive(*values):
    if not all(math.isfinite(v) and v>0 for v in values):
        raise ValueError("positive finite dimensions required")

@dataclass(frozen=True)
class TubeRecipe:
    length: float
    outer_radius: float
    inner_radius: float
    def validate(self):
        positive(self.length,self.outer_radius,self.inner_radius)
        if self.inner_radius>=self.outer_radius:
            raise ValueError("invalid wall thickness")
    def build(self):
        self.validate()
        import cadquery as cq
        return cq.Workplane("XY").circle(self.outer_radius*1000).circle(self.inner_radius*1000).extrude(self.length*1000)

@dataclass(frozen=True)
class HeatSinkRecipe:
    length: float
    width: float
    base: float
    fin_height: float
    fin_width: float
    count: int
    def validate(self):
        positive(self.length,self.width,self.base,self.fin_height,self.fin_width)
        if not isinstance(self.count,int) or self.count<2 or self.count*self.fin_width>=self.width:
            raise ValueError("invalid fin spacing")
    def build(self):
        self.validate()
        import cadquery as cq
        part=cq.Workplane("XY").box(self.length*1000,self.width*1000,self.base*1000)
        pitch=(self.width-self.fin_width)/(self.count-1)
        for i in range(self.count):
            y=-self.width/2+self.fin_width/2+i*pitch
            fin=cq.Workplane("XY").box(self.length*1000,self.fin_width*1000,self.fin_height*1000).translate((0,y*1000,(self.base+self.fin_height)*500))
            part=part.union(fin)
        if not part.val().isValid():
            raise ValueError("invalid solid")
        return part
