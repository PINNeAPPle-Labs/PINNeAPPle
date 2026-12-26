from pathlib import Path
import json,math
from PIL import Image,ImageDraw
root=Path("results");meta=json.loads((root/"steel_render_meta.json").read_text())
im=Image.open(root/"steel_native_raw.png").convert("RGB");canvas=Image.new("RGB",(1100,620),(13,20,32));canvas.paste(im,(0,0));d=ImageDraw.Draw(canvas)
d.text((22,514),"PINNeAPPle | Actual native P2 FEM - steel cantilever, deformation 1x",fill="white")
row=next(x for x in json.loads((root/"results.json").read_text()) if x["material"]=="steel" and x["mesh"]==[144,6,4])
d.text((22,533),f"Published static DIC tip: {row['DIC_static_mm']:.3f} mm | Native FEM: {row['FE_static_mm']:.3f} mm | {abs(row['relative_error_pct']):.2f}% absolute difference",fill="white")
lo,hi=meta["range_mm"]
for i in range(750):
    t=i/749;col=tuple(round(255*max(0,min(1,1.5-abs(4*t-x)))) for x in (3,2,1))
    d.line((22+i,556,22+i,572),fill=col)
d.text((22,579),f"{lo:.3g} mm",fill="white");d.text((680,579),f"{hi:.3g} mm",fill="white")
d.text((797,557),"Downward displacement [mm]",fill="white")
d.text((797,578),"Research only - no measured field",fill="white")
m_per_px=meta["m_per_px"];length=10**math.floor(math.log10(m_per_px*150));pixels=length/m_per_px
d.line((22,475,22+pixels,475),fill="white",width=3);d.text((22,458),f"{length:.3g} m",fill="white")
canvas.save(root/"steel_native_displacement.png")

