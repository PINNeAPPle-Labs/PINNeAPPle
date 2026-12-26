"""Independent operator and end-to-end checks for the closed 3D solver."""
import hashlib
from pathlib import Path
import runpy
import unittest

import numpy as np
from pinneapple_simulation.numerical_solvers.native_closed_box import (
    ClosedBoxConfig, ClosedBoxFV, _center, _div, _grad, _normal_zero,
)


class TestClosedBoxFV(unittest.TestCase):
    def test_measured_csv_sha256_lock_accepts_only_exact_newline_equivalence(self):
        root=Path(__file__).resolve().parents[1]/"benchmarks"/"native_closed_box"
        module=runpy.run_path(str(root/"compare.py"))
        lf=(root/"measured_profiles.csv").read_bytes().replace(b"\r\n",b"\n")
        crlf=lf.replace(b"\n",b"\r\n")
        self.assertEqual(hashlib.sha256(lf).hexdigest(),module["CHECKOUT_LOCK"])
        self.assertEqual(hashlib.sha256(crlf).hexdigest(),module["LOCK"])
        read=module["read_locked_csv"]
        self.assertEqual(len(read(lf)),72)
        self.assertEqual(read(lf),read(crlf))
        body_start=lf.index(b"\n")+1
        change_at=next(i for i in range(body_start,len(lf)) if lf[i:i+1].isdigit())
        changed=lf[:change_at]+(b"9" if lf[change_at:change_at+1]!=b"9" else b"8")+lf[change_at+1:]
        for corrupt in (changed,lf+b" ",lf.replace(b"\n",b"\r\n",1)):
            with self.assertRaisesRegex(ValueError,"SHA-256 lock"):
                read(corrupt)

    def test_neumann_projection_recovers_known_discrete_scalar(self):
        c=ClosedBoxConfig(shape=(8,6,10), lengths=(1.,.6,1.5),
                          viscosity=.01,duration=.1,steps=20,ramp_time=0)
        solver=ClosedBoxFV(c)
        xyz=solver.coordinates
        p=np.cos(np.pi*xyz[...,0]/c.lengths[0])*np.cos(2*np.pi*xyz[...,1]/c.lengths[1])*np.cos(
                3*np.pi*xyz[...,2]/c.lengths[2])
        q=_grad(p,c.h)
        after,recovered=solver.project(q)
        self.assertLess(np.max(np.abs(recovered-p)),1e-12)
        self.assertLess(np.max(np.abs(_div(after,c.h))),1e-11)
        self.assertTrue(all(np.max(abs(a))<1e-12 for a in after))

    def test_projection_idempotent_and_orthogonal(self):
        c=ClosedBoxConfig(shape=(7,8,9),viscosity=.01,duration=.1,steps=20,ramp_time=0)
        solver=ClosedBoxFV(c)
        rng=np.random.default_rng(43)
        q=tuple(rng.normal(size=a.shape) for a in solver.zero())
        _normal_zero(q)
        v,p=solver.project(q)
        self.assertLess(np.max(abs(_div(v,c.h))),1e-11)
        self.assertLess(abs(p.mean()),1e-12)
        grad=_grad(p,c.h)
        self.assertLess(abs(sum(np.sum(a*b) for a,b in zip(v,grad))),1e-9)
        new,_=solver.project(v)
        for a,b in zip(new,v):
            np.testing.assert_allclose(a,b,atol=1e-12)

    def test_viscous_operator_discrete_eigenmode_all_axes(self):
        c=ClosedBoxConfig(shape=(7,8,9), lengths=(.8,1.1,1.2), viscosity=.01,
                          lid_velocity=(0.,0.,0.),ramp_time=0,upwind_fraction=0,
                          duration=.1,steps=20)
        solver=ClosedBoxFV(c)
        # Analytic sine eigenmode sampled on each MAC grid. Discrete eigenvalue
        # of second-difference + exact homogeneous no-slip ghost closure.
        modes=(1,2,3)
        ev=-4*sum(np.sin(np.pi*k/(2*n))**2/h**2 for k,n,h in zip(modes,c.shape,c.h))
        q=[]
        for i in range(3):
            pos=[(np.arange(n+1) if j==i else np.arange(n)+.5)*h
                 for j,(n,h) in enumerate(zip(c.shape,c.h))]
            coords=np.meshgrid(*pos,indexing='ij')
            val=np.prod([np.sin(np.pi*k*x/L) for k,x,L in zip(modes,coords,c.lengths)],axis=0)
            q.append(val)
        q=tuple(q)
        _normal_zero(q)
        plus=solver.rhs(q,0)
        minus=solver.rhs(tuple(-a for a in q),0)
        for pos,neg,val in zip(plus,minus,q):
            np.testing.assert_allclose(.5*(pos-neg),c.viscosity*ev*val,atol=1e-12)

    def test_quiescent_solution(self):
        c=ClosedBoxConfig(shape=(6,6,8),viscosity=.01,lid_velocity=(0.,0.,0.),
                          ramp_time=0,duration=.1,steps=15,record_every=5)
        result=ClosedBoxFV(c).solve()
        self.assertTrue(np.array_equal(result["velocity"],np.zeros_like(result["velocity"])))
        self.assertEqual(result["diagnostics"]["max_divergence"],0.)

    def test_actual_rectangular_moving_lid_is_three_dimensional(self):
        c=ClosedBoxConfig(shape=(12,12,24),viscosity=.005,duration=2.,steps=200,
                          ramp_time=.03,record_every=100)
        r=ClosedBoxFV(c).solve()
        v=r["velocity"][-1]
        self.assertGreater(np.max(abs(v[...,2])),1e-4)
        self.assertGreater(np.max(abs(v[...,1])),1e-4)
        np.testing.assert_allclose(v[...,0],v[:,:,::-1,0],atol=1e-11)
        np.testing.assert_allclose(v[...,1],v[:,:,::-1,1],atol=1e-11)
        np.testing.assert_allclose(v[...,2],-v[:,:,::-1,2],atol=1e-11)
        self.assertLess(r["diagnostics"]["max_divergence"],1e-10)
        self.assertEqual(r["diagnostics"]["max_normal_wall_velocity"],0.)
        self.assertLess(r["diagnostics"]["max_momentum_update_defect"],1e-12)
        self.assertLess(r["diagnostics"]["max_cfl"],.4)

    def test_other_face_moves_tangentially(self):
        c=ClosedBoxConfig(shape=(6,8,10),lengths=(.6,.8,1.),viscosity=.02,
                          lid_axis=2,lid_side=1,lid_velocity=(.2,0.,0.),
                          ramp_time=.02,duration=.2,steps=40,record_every=20)
        r=ClosedBoxFV(c).solve()
        self.assertGreater(np.max(r["velocity"][-1,...,0]),0.)
        self.assertEqual(r["diagnostics"]["max_normal_wall_velocity"],0.)
        self.assertLess(r["diagnostics"]["max_divergence"],1e-10)

    def test_invalid_cases_refuse(self):
        for args in ({"shape":(2,8,8)},{"lid_velocity":(0.,1.,0.)},
                     {"steps":1,"viscosity":1.0},{"upwind_fraction":1.2}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ClosedBoxConfig(**args)


if __name__=='__main__':
    unittest.main()
