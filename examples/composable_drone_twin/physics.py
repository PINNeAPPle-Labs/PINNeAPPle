"""Conceptual vertical-flight twin; SI units, no flight-control certification."""
from dataclasses import dataclass, field
import math

@dataclass
class Rotor:
    k_thrust: float = 1.1e-5
    k_torque: float = 1.5e-7
    omega: float = 0.
    def thrust(self):
        return self.k_thrust * self.omega**2
    def shaft_power(self):
        return self.k_torque * self.omega**3
    def step(self, target, dt):
        self.omega += (max(0., min(1000., target))-self.omega)*(-math.expm1(-dt/.08))

@dataclass
class Battery:
    capacity_wh: float = 60.
    energy_wh: float = 60.
    def step(self, power, dt):
        self.energy_wh = max(0., self.energy_wh-power*dt/3600)

@dataclass
class Drone:
    mass: float = 1.4
    rotors: list = field(default_factory=lambda: [Rotor() for _ in range(4)])
    battery: Battery = field(default_factory=Battery)
    z: float = 0.
    vz: float = 0.
    def step(self, commands, dt):
        if len(commands)!=4 or not 0<dt<=.02 or not all(math.isfinite(x) for x in commands):
            raise ValueError("Four finite commands and 0 < dt <= 0.02 required")
        for rotor, command in zip(self.rotors, commands):
            rotor.step(command if self.battery.energy_wh>0 else 0., dt)
        thrust=sum(r.thrust() for r in self.rotors)
        power=sum(r.shaft_power() for r in self.rotors)/.85+5
        self.battery.step(power,dt)
        acceleration=(thrust-self.mass*9.81-.15*self.vz*abs(self.vz))/self.mass
        self.vz += acceleration*dt
        self.z += self.vz*dt
        if self.z<0:
            self.z=0.
            self.vz=max(0.,self.vz)
        return dict(z_m=self.z,vz_m_s=self.vz,thrust_N=thrust,power_W=power,soc=self.battery.energy_wh/self.battery.capacity_wh)
