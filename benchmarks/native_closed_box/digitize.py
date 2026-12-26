"""Record measured X marker centres before comparison to native cavity output.

Coordinates refer to pdftoppm 180dpi author-hosted PDF pages 18–20
(paper printed pages 186–188). Plot bounds are inner axes at ±0.5.
Cross markers are experiments; unmarked solid lines are original numerics and
not observations. Only clearly distinguishable interior marker positions
selected by a fixed near-coordinate sampling rule (four per branch per panel).
No experimental figure redistribution; use publisher/author source URL.
"""
import csv
from pathlib import Path

# figure, z, t, left/top/right/bottom of axis, observed pixel centers (ux horizontal branch, uy vertical branch).
# A 180dpi render has about 374px per unit; conservative ±4px manual digitization uncertainty.
PANELS=[
(11,0.,4,(351,341,726,713),[(373,532),(445,534),(623,528),(714,445)],[(527,374),(516,434),(546,621),(545,676)]),
(11,0.,8,(351,755,726,1126),[(391,949),(450,975),(616,924),(713,871)],[(468,801),(503,841),(563,1028),(554,1090)]),
(11,0.,12,(568,1168,944,1540),[(591,1366),(640,1403),(848,1329),(922,1306)],[(685,1209),(730,1261),(798,1447),(785,1497)]),
(12,.5,4,(350,341,725,713),[(390,533),(445,532),(640,526),(709,466)],[(496,389),(520,435),(546,617),(544,677)]),
(12,.5,8,(350,756,725,1127),[(392,946),(448,967),(615,924),(717,831)],[(465,795),(504,840),(561,1018),(555,1084)]),
(12,.5,12,(568,1168,943,1540),[(600,1364),(662,1404),(860,1324),(929,1274)],[(681,1205),(727,1261),(801,1445),(777,1499)]),
(13,.75,4,(353,342,728,714),[(392,532),(447,534),(632,530),(715,458)],[(505,384),(515,424),(548,619),(545,676)]),
(13,.75,8,(352,755,727,1127),[(391,947),(450,978),(645,918),(711,871)],[(478,802),(506,844),(567,1022),(553,1094)]),
(13,.75,12,(568,1168,943,1540),[(604,1374),(669,1404),(862,1329),(928,1277)],[(685,1193),(724,1260),(792,1449),(789,1500)]),
]


def main():
    out=Path('measured_profiles.csv')
    rows=[]
    for fig,z,t,bbox,ux,uy in PANELS:
        l,top,r,bottom=bbox
        for component,markers in (('ux',ux),('uy',uy)):
            for px,py in markers:
                xp=(px-l)/(r-l)-.5
                yp=.5-(py-top)/(bottom-top)
                # Primary chart: ux drawn horizontally in coordinate (1/2-y),
                # uy rotated to vertical coordinate (1/2-x); velocities scaled -1/2.
                if component=='ux':
                    x,y,u=.5,.5-xp,-2*yp
                else:
                    x,y,u=.5-yp,.5,-2*xp
                rows.append(dict(figure=fig,pdf_page=fig+7,time=t,z_paper=z,
                                 x=x,y=y,z_solver=z+1,component=component,velocity_over_lid_speed=u,
                                 marker_px=px,marker_py=py,axis_left=l,axis_top=top,
                                 axis_right=r,axis_bottom=bottom,
                                 digitization_position_bound=4/(r-l),
                                 digitization_velocity_bound=8/(bottom-top)))
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'measured markers')


if __name__=='__main__':
    main()
