"""Small-strain 3D density-based modal optimization on structured Hex8 grids.

Research pilot for ordinary civil laboratory/support structures, not a physical
qualification solver. SI units, consistent structural mass, fixed material masks
outside design variables, and smooth aggregation of several low elastic modes.
No automatic CAD extraction, stress/buckling constraints, contact, large strain,
rigid distributing attachments or industrial approval. Low-density modes and
mesh/regularization dependence require separate engineering verification.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp

_SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)

def hex8_matrices(size,young,poisson,density):
    """Fully integrated 24×24 isotropic elastic stiffness and consistent mass."""
    h=np.asarray(size,dtype=float)
    if h.shape!=(3,) or not np.isfinite(h).all() or np.any(h<=0) or not np.isfinite([young,poisson,density]).all() or young<=0 or density<=0 or not -1<poisson<.5:raise ValueError('invalid element dimensions or material')
    l=young*poisson/((1+poisson)*(1-2*poisson));mu=young/(2*(1+poisson));D=np.zeros((6,6));D[:3,:3]=l;D[np.arange(3),np.arange(3)]+=2*mu;D[3:,3:]=np.eye(3)*mu
    K=np.zeros((24,24));M=np.zeros((24,24));jac=float(np.prod(h)/8);gp=np.array([-1.,1.])/np.sqrt(3.)
    for a in gp:
        for b in gp:
            for c in gp:
                q=np.array([a,b,c]);terms=1+_SIGNS*q;N=terms.prod(1)/8
                G=np.stack([_SIGNS[:,j]*terms[:,(j+1)%3]*terms[:,(j+2)%3]/(4*h[j]) for j in range(3)],axis=1)
                B=np.zeros((6,24))
                for j in range(3):B[j,j::3]=G[:,j]
                for row,(i,j) in enumerate(((0,1),(1,2),(2,0)),3):B[row,i::3]=G[:,j];B[row,j::3]=G[:,i]
                K+=B.T@D@B*jac;M+=np.kron(np.outer(N,N),np.eye(3))*density*jac
    return K,M

@dataclass(frozen=True)
class Hex8Grid:
    shape: tuple[int,int,int]
    size: tuple[float,float,float]
    def __post_init__(self):
        if len(self.shape)!=3 or any(not isinstance(v,(int,np.integer)) or v<1 for v in self.shape):raise ValueError('element counts must be positive integers')
        h=np.asarray(self.size,float)
        if h.shape!=(3,) or not np.isfinite(h).all() or np.any(h<=0):raise ValueError('invalid cell size')
    @property
    def n_nodes(self):return int(np.prod(np.asarray(self.shape)+1))
    @property
    def n_el(self):return int(np.prod(self.shape))
    @property
    def cell_volume(self):return float(np.prod(self.size))
    @property
    def nodes(self):
        return np.stack(np.meshgrid(*(np.arange(n+1)*h for n,h in zip(self.shape,self.size)),indexing='ij'),axis=-1).reshape(-1,3)
    @property
    def centroids(self):
        return np.stack(np.meshgrid(*((np.arange(n)+.5)*h for n,h in zip(self.shape,self.size)),indexing='ij'),axis=-1).reshape(-1,3)
    @property
    def enodes(self):
        ijk=np.stack(np.meshgrid(*(np.arange(n) for n in self.shape),indexing='ij'),axis=-1).reshape(-1,3)
        offs=((_SIGNS+1)/2).astype(int);inds=ijk[:,None,:]+offs[None,:,:]
        return np.ravel_multi_index(inds.transpose(2,0,1),tuple(np.asarray(self.shape)+1))
    @property
    def edofs(self):return (3*self.enodes[:,:,None]+np.arange(3)).reshape(self.n_el,24)

class ModalDensity3D:
    """Generic modal objective compatible with topology.optimize(..., optimizer='mma').

    ``fixed_solid`` and ``fixed_void`` are boolean element masks, never optimizer
    variables. ``volumes`` refers to active design cells only. Convert a total
    material fraction with ``design_volfrac`` and filter active centroids only.
    The eigenvalue scale is fixed throughout the design campaign, so analytic
    derivatives are valid. Every included eigenvector is M-normalized. A repeated
    mode cluster straddling the truncation boundary is rejected, not silently
    treated as differentiable. Optional translational lumped masses are fixed.
    """
    def __init__(self,grid,young,poisson,density,fixed_dofs,*,fixed_solid=None,fixed_void=None,nodal_masses=None,penal=3.,stiffness_floor=1e-5,mass_floor=1e-3,n_modes=3,beta=12.,eigenvalue_scale=None,dense_limit=900):
        self.grid=grid;self.Ke,self.Me=hex8_matrices(grid.size,young,poisson,density);self.E=young;self.rho=density
        self.ndof=3*grid.n_nodes;self.edof=grid.edofs
        if not np.isfinite([penal,stiffness_floor,mass_floor,beta]).all() or penal<1 or not 0<stiffness_floor<1 or not 0<mass_floor<1 or beta<=0 or not isinstance(n_modes,(int,np.integer)) or n_modes<1 or not isinstance(dense_limit,(int,np.integer)) or dense_limit<1:raise ValueError('invalid modal configuration')
        self.penal=penal;self.stiffness_floor=stiffness_floor;self.mass_floor=mass_floor;self.n_modes=n_modes;self.beta=beta;self.dense_limit=dense_limit
        length=max(np.array(grid.shape)*np.array(grid.size));self.scale=float(eigenvalue_scale if eigenvalue_scale is not None else young/(density*length**2))
        if not np.isfinite(self.scale) or self.scale<=0:raise ValueError('invalid fixed eigenvalue scale')
        fixed=np.asarray(fixed_dofs)
        if fixed.ndim!=1 or not np.issubdtype(fixed.dtype,np.integer) or not len(fixed) or np.any(fixed<0) or np.any(fixed>=self.ndof):raise ValueError('invalid fixed DOFs')
        self.fixed=np.unique(fixed);self.free=np.setdiff1d(np.arange(self.ndof),self.fixed)
        if len(self.free)<=self.n_modes+1:raise ValueError('not enough free DOFs for modes and a guard mode')
        def mask(v):
            if v is None:return np.zeros(grid.n_el,bool)
            a=np.asarray(v)
            if a.shape!=(grid.n_el,) or a.dtype!=bool:raise ValueError('fixed masks must have one boolean per element')
            return a.copy()
        self.solid=mask(fixed_solid);self.void=mask(fixed_void)
        if np.any(self.solid&self.void):raise ValueError('overlapping fixed material masks')
        self.active=np.flatnonzero(~(self.solid|self.void));self.n=len(self.active)
        if not self.n:raise ValueError('no free design elements')
        self.volumes=np.full(self.n,grid.cell_volume);self.centroids=grid.centroids[self.active]
        masses=np.zeros(grid.n_nodes) if nodal_masses is None else np.asarray(nodal_masses,float)
        if masses.shape!=(grid.n_nodes,) or not np.isfinite(masses).all() or np.any(masses<0):raise ValueError('invalid fixed nodal masses')
        self.extra_mass=np.repeat(masses,3)
        self.row=np.repeat(self.edof,24,axis=1).ravel();self.col=np.tile(self.edof,(1,24)).ravel();self.last=None
    def design_volfrac(self,total_fraction):
        if not np.isfinite(total_fraction) or not 0<total_fraction<=1:raise ValueError('invalid total volume fraction')
        x=(total_fraction*self.grid.n_el-self.solid.sum())/self.n
        if not 0<x<=1:raise ValueError('total fraction infeasible for immutable masks')
        return float(x)
    def full_density(self,x):
        x=np.asarray(x,float)
        if x.shape!=(self.n,) or not np.isfinite(x).all() or np.any(x<0) or np.any(x>1):raise ValueError('invalid active density')
        f=self.solid.astype(float);f[self.active]=x;return f
    def assemble(self,x):
        f=self.full_density(x);k=self.stiffness_floor+(1-self.stiffness_floor)*f**self.penal;m=self.mass_floor+(1-self.mass_floor)*f
        K=sparse.csr_matrix(((k[:,None,None]*self.Ke).ravel(),(self.row,self.col)),shape=(self.ndof,self.ndof));M=sparse.csr_matrix(((m[:,None,None]*self.Me).ravel(),(self.row,self.col)),shape=(self.ndof,self.ndof))+sparse.diags(self.extra_mass)
        return K,M,f
    def evaluate(self,x):
        K,M,f=self.assemble(x);kf=K[self.free][:,self.free];mf=M[self.free][:,self.free];requested=self.n_modes+1
        if len(self.free)<=self.dense_limit:
            eig,V=eigh(kf.toarray(),mf.toarray(),subset_by_index=[0,requested-1],check_finite=True)
        else:
            eig,V=eigsh(kf,k=requested,M=mf,sigma=0,which='LM',tol=1e-9,v0=np.random.default_rng(0).normal(size=len(self.free)))
            order=np.argsort(eig);eig=eig[order];V=V[:,order]
        if not np.isfinite(eig).all() or eig[0]<=1e-10*self.scale:raise ValueError('singular/free rigid modes or nonpositive elastic eigenvalue')
        if eig[-1]-eig[-2]<=1e-6*max(abs(eig[-1]),self.scale*1e-3):raise ValueError('mode cluster crosses aggregation cutoff; include entire cluster')
        lam=eig[:self.n_modes];vec=V[:,:self.n_modes];z=-self.beta*lam/self.scale;weights=np.exp(z-logsumexp(z));objective=float(logsumexp(z)/self.beta)
        U=np.zeros((self.ndof,self.n_modes));U[self.free]=vec;ue=U[self.edof]
        strain=np.einsum('eik,ij,ejk->ek',ue,self.Ke,ue,optimize=True);mass=np.einsum('eik,ij,ejk->ek',ue,self.Me,ue,optimize=True)
        dk=(1-self.stiffness_floor)*self.penal*f**(self.penal-1);dm=1-self.mass_floor
        derivative=dk[:,None]*strain-dm*mass*lam
        gradient=-(derivative@weights)[self.active]/self.scale
        residual=np.linalg.norm(kf@vec-(mf@vec)*lam,axis=0)/np.maximum(np.linalg.norm(kf@vec,axis=0),1e-30)
        self.last={'frequencies_hz':np.sqrt(lam)/(2*np.pi),'eigenvalues':lam,'mode_weights':weights,'relative_residuals':residual,'full_density':f,'mass_orthogonality_error':float(np.linalg.norm(vec.T@(mf@vec)-np.eye(self.n_modes)))}
        return objective,gradient
