"""Run reservoir, generate VeriPhysics case and optionally interactive HTML."""
import argparse
from pinneapple_simulation.oilfield.reservoir import simulate_reservoir
from pinneapple_simulation.oilfield.verification import reservoir_case
from pinneapple_simulation.oilfield.viewer import write_viewer

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--html"); p.add_argument("--days",type=float,default=100)
    a=p.parse_args(); result=simulate_reservoir(days=a.days)
    print(reservoir_case(result).assess().render())
    if a.html:
        write_viewer(result,a.html)
