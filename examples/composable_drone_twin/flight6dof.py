"""Research-only rigid body model, SI, world Z up, quaternion scalar last."""
import numpy as np
from scipy.spatial.transform import Rotation
from dataclasses import dataclass, field

@dataclass
class Flight:
    mass: float = 1.4
    inertia: np.ndarray = field(default_factory=lambda: np.array([.025,.025,.045]))
    pos: np.ndarray = field(default_factory=lambda: np.array([0.,0.,1.]))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    attitude: Rotation = field(default_factory=Rotation.identity)
    rate: np.ndarray = field(default_factory=lambda: np.zeros(3))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(4))
    energy: float = 60.
    arms: np.ndarray = field(default_factory=lambda: np.array([[.23,.23,0],[-.23,.23,0],[-.23,-.23,0],[.23,-.23,0]]))
    spin: np.ndarray = field(default_factory=lambda: np.array([1,-1,1,-1]))
    rotor_model: object = None
    def step(self, command, dt=.005, wind=(0,0,0)):
        command=np.asarray(command,float); wind=np.asarray(wind,float)
        if command.shape!=(4,) or wind.shape!=(3,) or not np.isfinite(command).all() or not np.isfinite(wind).all() or not 0<dt<=.01:
            raise ValueError("Invalid command, wind or timestep")
        target=np.clip(command,0,1000) if self.energy>0 else np.zeros(4)
        self.omega+=(target-self.omega)*(-np.expm1(-dt/.08))
        loads=np.column_stack((1.1e-5*self.omega**2,1.5e-7*self.omega**2)) if self.rotor_model is None else np.asarray(self.rotor_model(self.omega),float)
        if loads.shape!=(4,2) or not np.isfinite(loads).all() or (loads<0).any(): raise ValueError('Invalid rotor loads')
        thrust=loads[:,0]
        torque=np.cross(self.arms,np.column_stack((np.zeros((4,2)),thrust))).sum(axis=0)
        torque[2]+=np.dot(self.spin,loads[:,1])
        power=float(np.dot(loads[:,1],self.omega)/.85+5)
        self.energy=max(0,self.energy-power*dt/3600)
        rel=self.vel-wind
        force=self.attitude.apply([0,0,thrust.sum()])-.15*np.linalg.norm(rel)*rel
        self.vel+=(force/self.mass+[0,0,-9.81])*dt
        self.pos+=self.vel*dt
        self.rate+=(torque-np.cross(self.rate,self.inertia*self.rate))/self.inertia*dt
        self.attitude=self.attitude*Rotation.from_rotvec(self.rate*dt)
        if self.pos[2]<0:
            self.pos[2]=0; self.vel[2]=max(0,self.vel[2])
        return dict(position=self.pos.tolist(),velocity=self.vel.tolist(),quaternion=self.attitude.as_quat().tolist(),body_rate=self.rate.tolist(),rotor_rad_s=self.omega.tolist(),thrust_N=thrust.tolist(),power_W=power,soc=self.energy/60)
    def hover_command(self):
        return np.full(4,np.sqrt(self.mass*9.81/(4*1.1e-5)))
