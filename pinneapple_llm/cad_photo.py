"""Compare a calibrated planar silhouette, not an arbitrary perspective photograph."""
def photo_gates(dxf, photo, *, bounds_mm, threshold=128, dark_foreground=True, min_iou=0.95):
    import numpy as np
    from PIL import Image, ImageDraw

    from pinneapple_veriphysics.check_record import CheckResult

    from .cad_quality import profile
    shape,closed,simple=profile(dxf)
    if not closed or not simple or not shape.is_valid:
        return [CheckResult("photo_iou","not run",message="invalid CAD profile")]
    with Image.open(photo) as im:
        if im.width*im.height>16_000_000:
            raise ValueError("image too large")
        gray=np.asarray(im.convert("L"))
    h,w=gray.shape
    x0,y0,x1,y1=map(float,bounds_mm)
    if not x1>x0 or not y1>y0:
        raise ValueError("invalid calibration")
    if shape.bounds[0]<x0 or shape.bounds[1]<y0 or shape.bounds[2]>x1 or shape.bounds[3]>y1:
        return [CheckResult("photo_iou","fail",0,min_iou,message="CAD outside calibrated image")]
    ref=gray<threshold if dark_foreground else gray>threshold
    mask=Image.new("1",(w,h))
    draw=ImageDraw.Draw(mask)
    def pixels(ring):
        return [((x-x0)/(x1-x0)*(w-1),(y1-y)/(y1-y0)*(h-1)) for x,y in ring.coords]
    for p in (shape.geoms if shape.geom_type=="MultiPolygon" else [shape]):
        draw.polygon(pixels(p.exterior),fill=1)
        for hole in p.interiors:
            draw.polygon(pixels(hole),fill=0)
    cad=np.asarray(mask,dtype=bool)
    union=np.count_nonzero(ref|cad)
    if not ref.any() or not union:
        return [CheckResult("photo_iou","not run",message="empty reference mask")]
    iou=float(np.count_nonzero(ref&cad)/union)
    return [CheckResult("photo_iou","pass" if iou>=min_iou else "fail",iou,min_iou,
                        message="calibrated silhouette; annotations must be removed")]
