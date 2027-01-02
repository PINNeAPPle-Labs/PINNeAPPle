import externos as e
from externos import np,tm,pi,sin,cos,rod,ball,pipe,S,G,D,K,primitive
gold='f59639';blue='19c2dc';red='db5843';steel='798ba4'
def group(n):
 global label
 label=n
def put(m,c,name):
 e.original(m,c,label+'_'+name)
e.original=e.put;e.put=put
def box(p,d,c,angle=0):
 m=tm.creation.box(d);m.apply_transform(tm.transformations.rotation_matrix(angle,[0,0,1]))
 put(m.apply_translation(p),c,'bloco')
def joint(x,z,r):
 group('Atuador')
 for a,b,k,c in [(1,-.3,.94,G),(-.3,-.55,1,gold),(-.55,-.71,.87,K),(-.71,-.8,.55,steel),(-.8,-.9,.31,blue)]:
  rod((x,a*r,z),(x,b*r,z),r*k,c)
 for t in np.arange(10)*pi/5:
  p=x+.72*r*cos(t);h=z+.72*r*sin(t)
  rod((p,-.7*r,h),(p,-.78*r,h),.095*r,S,6)
def robot(g):
 group('Chassi')
 rod((0,2,88),(0,2,171),2.5,steel)
 for z,w in [(89,11),(139,21),(165,6)]:rod((-w,0,z),(w,0,z),2.2,G)
 for z in range(96,114,4):rod((0,2,z),(0,2,z+2),4,gold)
 box((0,1,126),(20,6,24),G)
 group('Energia')
 for i in range(4+g):
  x=(i-(3+g)/2)*17/(4+g)
  rod((x,-4,114),(x,-4,127),7.6/(4+g),[red,blue,gold][g-1])
 for z in (114,127):box((0,-4,z),(19,4,1.4),S)
 group('Controle')
 box((0,-3,134),(19,2,11),'107674')
 for x in [-6,0,6]:
  box((x,-4.3,134),(4,1,6),K)
  for i in range(4):box((x,-5,132+i*1.25),(3,.5,.42),S)
 group('Visao')
 box((0,0,166),(12,7,10),G)
 for x in (-3,3):
  for y,r,c in [(-5,2.6,gold),(-6,2,K),(-7,1.3,blue)]:rod((x,0 if y==-5 else y+1,166),(x,y,166),r,c)
 for s in [-1,1]:
  for x,z,r in [(11,88,5),(12,51,4.5),(12,9,3.3),(21,139,5.3),(26,110,4)]:
   joint(x*s,z,r)
  wave=g==2 and s==1
  wrist=(35,-13,130) if wave else (31*s,-3,89)
  for a,b,r in [((11*s,0,88),(12*s,0,51),3),((12*s,0,51),(12*s,0,9),2.1),((21*s,0,139),(26*s,0,110),2.5),((26*s,0,110),wrist,1.8)]:
   group('Transmissao')
   a,b=np.array(a),np.array(b);v=b-a
   rod(a,b,r*.62,S);rod(a+.16*v,a+.63*v,r,G)
   for t in [.18,.54,.65]:rod(a+t*v,a+(t+.04)*v,r*1.08,gold)
   group('Chicote')
   pipe([a+[0,-2,0],a+.3*v+[s*r,-r,0],a+.72*v+[s*r,-r,0],b+[0,-2,0]],.43,blue)
  pipe([(s*3,-2,161),(s*5,-2,144),(s*16,-2,140),(s*21,-2,139)],.65,blue)
  pipe([(s*9,-3,120),(s*8,-4,108),(s*7,-3,94),(s*11,-2,89)],.68,blue)
  group('Extremidades')
  rod((12*s,0,9),(12*s,-11,5),2.3,steel)
  h=1 if wave else -1
  w=np.array(wrist)
  group('Punho')
  rod(w+[-2,0,0],w+[2,0,0],1.4,steel)
  rod(w+[0,-1.6,0],w+[0,1.6,0],.8,blue)
  box(w+[0,0,h*4],(5.5,1.8,6),G)
  group('Polegar')
  thumb=w+[-3*s,0,4*h]
  bend=w+[-5*s,-1,7*h]
  rod(thumb,bend,.68,gold)
  ball(bend,.78,S)
  rod(bend,w+[-7*s,-2,10*h],.58,steel)
  if g>=2:
   group('Plantar')
   box((12*s,-4,3),(6,14,.8),G)
   for y in (-9,1):
    rod((12*s,y,2.6),(12*s,y,2),1.4,blue)
  group('Dedos')
  for i in range(4):
   u=np.array(wrist)+[(i-1.5)*1.8,0,8*h]
   tip=u+[(i-1.5)*(.95 if wave else .32),-1,(9-abs(i-1))*h]
   mid=(u+tip)/2
   rod(wrist,u,.52,gold)
   for pivot in (u,mid):
    ball(pivot,.62,blue)
   rod(u,mid,.46,S)
   rod(mid,tip,.39,steel)
   if g>=2:
    group('Tatil')
    ball(tip,.55,blue)
    group('Dedos')
def engine(g):
 group('Revestimento')
 z=np.linspace(0,66,40);w=34.5-19*(z/66)**1.55
 points=list(zip(w,z))+[(11,71),(8,77),(10,85),(10,103)]
 profile=points+[(x-1,y) for x,y in reversed(points)]+[points[0]]
 m=tm.creation.revolve(profile,sections=96)
 put(m.slice_plane([0,0,0],[0,1,0]),'b76135','corte')
 for a in np.linspace(.05,pi-.05,17):
  pipe([(x*cos(a),x*sin(a),y) for x,y in [(33,1),(31,17),(26,36),(20,52),(14,66),(7,76),(9,89),(9,101)]],.44,gold)
 group('Placa')
 for z,r,c in [(101,10,gold),(104,11,steel),(107,10,blue)]:
  rod((0,0,z),(0,0,z+2),r,c)
 for x in range(-8,9,2):rod((x,-3,98),(x,-3,101),.58,S)
 for x,base,r in [(0,110,9),(24,91,6)]:
  group('Eixo')
  rod((x,0,base),(x,0,base+45),r*.26,S)
  for j in range(3):
   z=base+5+13*j
   group('Rotor')
   rod((x,0,z),(x,0,z+1.2),r,steel)
   rod((x,0,z+1),(x,0,z+7),r*.45,G)
   for t in np.arange(14)*pi/7:
    box((x+r*.66*cos(t),r*.66*sin(t),z+4),(r*.62,.65,5),gold if j!=1 else blue,t+.36)
   group('Mancal')
   rod((x,0,z+7),(x,0,z+9),r*.63,S)
 group('Coletores')
 for s in [-1,1]:
  pipe([(s*4,0,155),(s*10,-1,146),(s*11,-2,120),(s*7,-2,108)],1.15,blue if s==1 else red)
 pipe([(24,0,92),(21,0,86),(14,0,90),(10,0,104)],1.55,blue)
 group('Cabecote')
 rod((0,0,154),(0,0,174),4.5,G)
 for z in (155,159,164,168,172):rod((0,0,z),(0,0,z+1.5),5.5,gold)
for name,outer,inner in [('Gen',e.human,robot),('Raptor',e.engine,engine)]:
 for g in range(1,4):
  file=name+str(g);group('Exterior');e.scene=tm.Scene();outer(g)
  outside=e.scene;e.scene=tm.Scene();inner(g)
  for key,m in outside.geometry.items():
   if m.bounds[1,1]<=0:continue
   c=m.visual.material.baseColorFactor
   if m.bounds[0,1]<0:
    m=tm.Trimesh(m.vertices,m.faces).slice_plane([0,0,0],[0,1,0])
   if len(m.faces):e.original(m,bytes(c[:3]).hex(),'Exterior_'+key)
  for key,m in list(e.scene.geometry.items()):
   e.scene.delete_geometry(key);e.scene.add_geometry(m,node_name=key,geom_name=key)
  e.scene.apply_transform(tm.transformations.rotation_matrix(-pi/2,[1,0,0])@np.diag([.01,.01,.01,1]))
  e.scene.export(file+'_corte.glb')
  test=tm.load_scene(file+'_corte.glb');assert all(np.isfinite(m.vertices).all() for m in test.geometry.values())
  assert test.extents[1]<1.82 and test.extents[2]<.85, test.extents
  print(file,len(test.geometry))
