"""Explicit editable CAD recipe for rectangular plates with through holes."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PlateRecipe:
    length: float
    width: float
    thickness: float
    holes: tuple[tuple[float,float,float],...]=()
    def validate(self):
        if not all(math.isfinite(v) and v>0 for v in (self.length,self.width,self.thickness)):
            raise ValueError("positive finite dimensions required")
        for i,(x,y,r) in enumerate(self.holes):
            if not all(map(math.isfinite,(x,y,r))) or r<=0 or abs(x)+r>=self.length/2 or abs(y)+r>=self.width/2:
                raise ValueError("hole intersects plate boundary")
            for a,b,s in self.holes[:i]:
                if math.hypot(x-a,y-b)<=r+s:
                    raise ValueError("overlapping holes")
    def build(self):
        """Build an editable CadQuery workplane; dimensions are metres."""
        self.validate()
        import cadquery as cq
        part=cq.Workplane("XY").box(self.length*1000,self.width*1000,self.thickness*1000)
        for x,y,r in self.holes:
            cutter=cq.Workplane("XY").center(x*1000,y*1000).circle(r*1000).extrude(self.thickness*1000,both=True)
            part=part.cut(cutter)
        if not part.val().isValid():
            raise ValueError("invalid regenerated solid")
        return part
