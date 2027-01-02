import numpy as np,trimesh as tm
from scipy.interpolate import PchipInterpolator,CubicSpline
from pinneapple_design.geometry.gen.primitives import build_mesh
from math import sin,cos,pi
D='222733';K='090e17';W='e4e5e0';S='a7b2c1';G='515969';B='837459';R='ca2334'
def put(m,c,name):
 m.visual=tm.visual.TextureVisuals(material=tm.visual.material.PBRMaterial(baseColorFactor=[*bytes.fromhex(c),255],metallicFactor=.28 if c in [W,D] else .72,roughnessFactor=.18 if c==K else .36))
 scene.add_geometry(m,geom_name=name+str(len(scene.geometry)))
def primitive(kind,**kw):
 a=build_mesh(kind,**kw);return tm.Trimesh(a.vertices,a.faces)
def ball(p,r,c):
 m=primitive('sphere');m.apply_scale(r);put(m.apply_translation(p),c,'joint')
def rod(a,b,r,c,n=32):
 a,b=np.array(a),np.array(b)
 m=primitive('cylinder',radius=r,height=np.linalg.norm(a-b),sections=n)
 m.apply_transform(tm.geometry.align_vectors([0,0,1],b-a))
 put(m.apply_translation((a+b)/2),c,'shaft')
def shell(rows,c,x=0,y=0,lean=0,p=1):
 z=np.linspace(rows[0][0],rows[-1][0],len(rows)*4)
 w,d=PchipInterpolator(np.array(rows)[:,0],np.array(rows)[:,1:],axis=0)(z).T
 t=np.arange(64)*pi/32
 f=lambda a:np.sign(a)*abs(a)**p
 v=np.stack([x+lean*(z[:,None]-z[0])+np.outer(w,f(np.cos(t))),y+np.outer(d,f(np.sin(t))),np.outer(z,np.ones(64))],2).reshape(-1,3)
 faces=[]
 for i in range(len(v)-64):
  j=i//64*64+(i+1)%64;faces.extend([(i,j,j+64),(i,j+64,i+64)])
 for i in range(1,63):faces.extend([(0,i+1,i),(-64,i-64,i-63)])
 put(tm.Trimesh(v,faces),c,'panel')
def pipe(points,r,c):
 a=CubicSpline(np.arange(len(points)),points)(np.linspace(0,len(points)-1,40))
 from pinneapple_design.geometry.gen.primitives import _rmf_frames
 a,T,N,H=_rmf_frames(a)
 t=np.arange(20)*pi/10
 v=(a[:,None,:]+r*(N[:,None,:]*np.cos(t)[None,:,None]+H[:,None,:]*np.sin(t)[None,:,None])).reshape(-1,3)
 faces=[]
 for i in range(len(v)-20):
  j=i//20*20+(i+1)%20;faces.extend([(i,j,j+20),(i,j+20,i+20)])
 for i in range(1,19):faces.extend([(0,i+1,i),(-20,i-20,i-19)])
 m=tm.Trimesh(v,faces);m.fix_normals();put(m,c,'tube')
def human(g):
 armor=[S,W,W][g-1];skin=[G,W,D][g-1]
 shell([(84,9,8),(91,16,10),(103,13,9),(128,16,10),(143,21,11),(150,9,8)],D,p=.78)
 shell([(105 if g!=3 else 115,9 if g!=3 else 6,6),(122,13,10),(137,18,12),(143,17,10)],armor,y=-2,p=.72)
 rod((0,0,146),(0,0,161),6,K)
 shell([(153,5,6),(158,8,9),(170,9,10),(176,7,8),(179,2,3)],D,p=.8)
 shell([(155,4,4),(161,7.7,6),(171,8.5,6),(176,6,4),(177,3,2)],K,y=-5,p=.75)
 if g==2:pipe([(-8,-8,173),(-7,-10,165),(-5,-10,158),(0,-10,156),(6,-10,159)],.48,'46d4d4')
 if g==3:
  for i in range(3):ball((0,-11,170-i*2),(3-i*.5,.4,.35),G)
 for s in [-1,1]:
  def q(x,z,y=0):return (s*x,y,z)
  ball(q(11,87),(6,7,7),K)
  rod(q(11,88),q(12,54),5,K)
  shell([(53,4,5),(62,6,7),(78,8,8),(84,6,6)],skin,12*s,lean=-.04*s)
  ball(q(12,51),(5,5,5),D if g==3 else K)
  rod(q(12,51),q(12,8),3.3,D)
  shell([(8,3,3),(18,3.8,4),(38,5.8,6),(47,4.5,5),(51,4,5)],skin,12*s)
  ball(q(12,5,-4),(5.6,11,4.8),G if g==1 else D)
  ball(q(12,9),(4,5,5),D)
  if g<3:
   ball(q(12,50,-4),(4,2,5),armor)
   rod(q(16,40),q(16,23),1.7,K)
  ball(q(21,139),(6,7,7),armor)
  rod(q(21,140),q(26,111),4,K)
  shell([(113,4,4),(130,5.5,6),(139,5,5)],armor if g>1 else G,26*s,lean=-.19*s)
  ball(q(26,110),5,K)
  wave=g==2 and s==1
  a=np.array(q(26,110));b=np.array(q(35,130,-13) if wave else q(31,89,-3))
  rod(a,b,3.5,G);rod(a*.85+b*.15,b*.77+a*.23,4.2,armor)
  h=1 if wave else -1
  ball(b,3,K);ball(b+[0,0,h*5],(4,2,6),S if g<3 else D)
  for i in range(4):
   off=(i-1.5)*1.85
   u=b+[off,0,h*8];v=u+[off*(.65 if wave else .18),-1,h*(9-abs(i-1))]
   rod(u,v,.79,S if g==1 else D);ball(v,.8,K)
  rod(b+[-s*3,0,h*4],b+[-s*7,-2,h*10],1.1,skin)
  if g==1:
   for x,z,X,Z in [(24,138,29,113),(15,84,13,56),(9,83,8,57),(9,46,12,10),(28,109,33,88)]:
    rod(q(x,z,-6),q(X,Z,-5),1.1,S)
   for z,x in [(89,11),(51,12),(110,26),(139,21),(10,12)]:rod(q(x-5,z),q(x+5,z),3,S)
   ball(q(10,91,-7),(5,4,4),G)
  if g==3:ball(q(13,129,-6),(3,4,10),B)
 if g==1:rod((0,0,96),(0,-12,96),5,S)
def engine(g):
 c=[B,'899c9b',D][g-1];metal=S if g<3 else G
 z=np.linspace(0,66,32);w=36-19*(z/66)**1.55
 profile=list(zip(w,z))+list(zip(w[::-1]-1.3,z[::-1]))+[(36,0)]
 put(tm.creation.revolve(profile,sections=96),c,'bell')
 def cyl(x,z,h,r,col):rod((x,0,z),(x,0,z+h),r,col,64)
 cyl(0,64,43,13,D)
 for x,base,r in [(0,91,14),(24,87,8)]:
  cyl(x,base,51,r*.83,D)
  for i in range(13):
   cyl(x,base+4*i,3,r*(1+.22*sin(i*.7)),metal if i%3==0 else D)
  for level in [base+16,base+45]:
   cyl(x,level,2,r+3,metal)
   for t in np.arange(16)*pi/8:
    a=(x+(r+1)*cos(t),(r+1)*sin(t))
    rod((*a,level+2),(*a,level+3.6),.85,S,6)
 for z,r in [(0,36.3),(64,21),(67,18),(79,15),(95,16),(102,17),(106,17),(140,13),(148,12),(154,10),(163,8)]:
  cyl(0,z,1.5,r,metal)
 cyl(0,140,24,9,G);cyl(0,164,10,7,S);cyl(0,174,3,7.4,R if g==2 else K)
 for i in range(12):
  t=i*pi/6;rod((10*cos(t),10*sin(t),139),(8*cos(t),8*sin(t),156),1.1,metal)
 for x in [-8,0,8]:rod((x,0,132),(x,-14,132),3,G);rod((x,-14,132),(x,-15,132),2,S)
 pipe([(-12,0,71),(-10,-15,80),(9,-17,83),(20,-14,107),(29,-10,127),(34,0,124),(26,0,113)],4.1,D if g==3 else S)
 pipe([(12,2,73),(24,2,77),(27,0,91)],3,G)
 pipe([(5,0,135),(16,-3,143),(23,0,135)],1.3,S)
 if g<3:
  rng=np.random.default_rng(g)
  for i in range(42 if g==1 else 15):
   t=i*2.4;zz=rng.uniform(70,130);u=rng.uniform(21,34)
   pipe([(12*cos(t),12*sin(t),zz),(u*cos(t),u*sin(t),zz+9),(u*cos(t+.4),u*sin(t+.4),zz+33),(10*cos(t+.8),10*sin(t+.8),zz+43)],rng.uniform(.6,1.7),R if g==2 and i%4==0 else [G,S,D][i%3])
  for z in range(81,166,13):cyl(0,z,2,20,G)
  rod((-21,-8,65),(-21,-8,132),1,S)
  if g==2:pipe([(-8,-9,152),(-24,-14,140),(-23,-18,115),(-22,-18,99),(7,-21,102)],1.35,R)
for name,func in [('Gen',human),('Raptor',engine)]:
 for g in range(1,4):
  scene=tm.Scene();func(g)
  scene.apply_transform(tm.transformations.rotation_matrix(-pi/2,[1,0,0])@np.diag([.01,.01,.01,1]))
  file=name+str(g)+'.glb';scene.export(file)
  check=tm.load_scene(file);assert all(np.isfinite(m.vertices).all() for m in check.geometry.values())
  print(file,len(check.geometry),check.extents)
