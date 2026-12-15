"""Drawing preprocessing; inferred dimensions require independent confirmation."""
import math
import re


def rectify_image(source, destination, *, corners=None, aspect_ratio=None):
    import cv2
    import numpy as np
    im=cv2.imread(str(source))
    if im is None:
        raise ValueError("unreadable image")
    if im.shape[0]*im.shape[1]>20_000_000:
        raise ValueError("image too large")
    if corners is None:
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),50,150)
        contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        corners=None
        for c in sorted(contours,key=cv2.contourArea,reverse=True):
            p=cv2.approxPolyDP(c,0.02*cv2.arcLength(c,True),True)
            if len(p)==4 and cv2.isContourConvex(p) and cv2.contourArea(p)>0.25*im.shape[0]*im.shape[1]:
                corners=p.reshape(4,2)
                break
        if corners is None:
            raise ValueError("no reliable document quadrilateral; provide corners")
    p=np.asarray(corners,dtype=np.float32).reshape(4,2)
    if not np.isfinite(p).all():
        raise ValueError("invalid corners")
    center=p.mean(axis=0)
    p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
    p=np.roll(p,-int(np.argmin(p.sum(axis=1))),axis=0)
    if not cv2.isContourConvex(p) or abs(cv2.contourArea(p))<100:
        raise ValueError("degenerate quadrilateral")
    w=max(np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[2]-p[3]))
    h=max(np.linalg.norm(p[3]-p[0]),np.linalg.norm(p[2]-p[1]))
    if aspect_ratio is not None:
        if not math.isfinite(aspect_ratio) or aspect_ratio<=0:
            raise ValueError("invalid aspect ratio")
        w=h*aspect_ratio
    w,h=int(w),int(h)
    if min(w,h)<2 or w*h>20_000_000:
        raise ValueError("invalid output size")
    matrix=cv2.getPerspectiveTransform(p,np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    if not cv2.imwrite(str(destination),cv2.warpPerspective(im,matrix,(w,h))):
        raise OSError("write failed")
    return {"path":str(destination),"corners":p.tolist(),"homography":matrix.tolist(),"metric_aspect_known":aspect_ratio is not None}

def extract_dimensions(source, *, min_confidence=60):
    import pytesseract
    from PIL import Image
    data=pytesseract.image_to_data(Image.open(source),config="--psm 11",output_type=pytesseract.Output.DICT)
    out=[]
    pattern=re.compile(r"^(?P<prefix>[Ø⌀Rr])?\s*(?P<value>\d+(?:[.,]\d+)?)\s*(?P<unit>mm|cm|m|°)?$")
    for i,token in enumerate(data["text"]):
        m=pattern.fullmatch(token.strip())
        confidence=float(data["conf"][i])
        if not m or confidence<min_confidence:
            continue
        prefix=m["prefix"] or ""
        out.append({"text":token,"value":float(m["value"].replace(",",".")),
                    "kind":"diameter" if prefix in ("Ø","⌀") else "radius" if prefix else "unassigned",
                    "unit":m["unit"],"confidence":confidence,
                    "bbox_px":[data[k][i] for k in ("left","top","width","height")],
                    "status":"unconfirmed"})
    return out
