"""Physics checks for the Ye et al. (2024) reproduction: the network, the MOC and the EWC system."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import network as net
import numpy as np

HERE = Path(__file__).resolve().parent


class Topology(unittest.TestCase):
    def test_the_seven_pipe_network_is_connected_as_figure_2a_shows(self):
        network = net.seven_pipe_network()
        self.assertEqual(network.check(), [])
        self.assertEqual(network.junctions, [1, 2, 3, 4, 5])
        self.assertEqual(network.reservoirs, {6: 50.0, 7: 48.0})
        self.assertEqual(network.demand_node, 3)
        ends = {(pipe.name, pipe.start, pipe.end) for pipe in network.pipes}
        self.assertIn(("P6", 1, 5), ends)
        self.assertIn(("P7", 5, 2), ends)

    def test_every_pipe_carries_the_paper_parameters(self):
        for pipe in net.seven_pipe_network().pipes:
            self.assertEqual((pipe.length, pipe.diameter, pipe.wave_speed, pipe.friction),
                             (50.0, 0.2, 1000.0, 0.012))


class SteadyState(unittest.TestCase):
    def setUp(self):
        self.network = net.seven_pipe_network()
        self.steady = net.steady_state(self.network, 0.0)

    def test_heads_sit_between_the_two_reservoirs(self):
        for node in (1, 2, 3, 4, 5):
            self.assertGreater(self.steady["heads"][node], 48.0)
            self.assertLess(self.steady["heads"][node], 50.0)
        self.assertGreater(self.steady["heads"][1], self.steady["heads"][4])

    def test_every_pipe_obeys_darcy_weisbach(self):
        heads = {**self.steady["heads"], **self.network.reservoirs}
        for pipe in self.network.pipes:
            q = self.steady["flows"][pipe.name]
            expected = pipe.friction * pipe.length * q * abs(q) / (2 * net.G * pipe.diameter * pipe.area ** 2)
            self.assertAlmostEqual(heads[pipe.start] - heads[pipe.end], expected, places=8)

    def test_no_flow_is_lost_at_the_junctions(self):
        inflow = {node: 0.0 for node in self.network.junctions}
        for pipe in self.network.pipes:
            q = self.steady["flows"][pipe.name]
            if pipe.end in inflow:
                inflow[pipe.end] += q
            if pipe.start in inflow:
                inflow[pipe.start] -= q
        for node, balance in inflow.items():
            self.assertAlmostEqual(balance, 0.0, places=10, msg=f"node {node}")


class MethodOfCharacteristics(unittest.TestCase):
    def test_a_closed_network_holds_its_steady_state(self):
        """A demand equal to the steady flow must not move the solution: no transient is excited."""
        network = net.seven_pipe_network()
        steady = net.steady_state(network, 0.0)
        constant = lambda t: 0.0                       # noqa: E731 - a steady demand of zero
        transient = net.moc_transient(network, constant, t_end=0.2, reaches=20)
        for node in (1, 2, 3, 4, 5):
            self.assertLess(np.abs(transient.heads[node] - steady["heads"][node]).max(), 1e-9)

    def test_the_first_step_obeys_the_characteristic_impedance(self):
        """A demand step at a node between two equal pipes halves the head change: B ΔQ / 2."""
        network = net.seven_pipe_network()
        impedance = network.pipes[0].impedance
        step = lambda t: 0.01 if t > 0 else 0.0        # noqa: E731
        transient = net.moc_transient(network, step, t_end=0.05, reaches=20)
        drop = transient.heads[3][1] - transient.heads[3][0]
        self.assertAlmostEqual(drop, -impedance / 2 * 0.01, places=6)

    def test_the_grid_is_courant_one_at_the_papers_time_step(self):
        transient = net.moc_transient(net.seven_pipe_network(), lambda t: 0.0, t_end=0.05, reaches=40)
        self.assertAlmostEqual(transient.dt, 0.00125, places=12)
        self.assertAlmostEqual(transient.dx, 1.25, places=12)


class ElasticWaterColumn(unittest.TestCase):
    def test_three_elements_per_pipe_give_the_papers_state_count(self):
        network = net.seven_pipe_network()
        system = net.ewc_system(network, 3)
        self.assertEqual(len(system.elements), 21)          # Table 1: 21 elements
        self.assertEqual(len(system.nodes), 19)             # 5 junctions + 14 element interfaces
        self.assertEqual(system.n_states, 40)               # 21 flows + 19 heads
        with_unknowns = net.ewc_system(network, 3, unknown_reservoir=6, unknown_demand_node=3)
        self.assertEqual(with_unknowns.equations_used(), 38)

    def test_mass_is_conserved_by_the_continuity_residual(self):
        """Away from the demand node the right-hand side of the continuity equation sums to zero."""
        network = net.seven_pipe_network()
        system = net.ewc_system(network, 3)
        steady = net.steady_state(network, 0.0)
        flows = np.array([steady["flows"][element["pipe"]] for element in system.elements])
        heads = np.array([steady["heads"].get(entry["node"], 0.0) for entry in system.nodes])
        _, d_heads = net.ewc_rhs(system, network, flows, heads, demand=0.0)
        # the steady flows balance to solver precision, i.e. head rates far below 1e-6 m/s
        self.assertLess(np.abs(d_heads).max(), 1e-6)

    def test_the_ewc_converges_to_the_moc_as_the_pipe_is_refined(self):
        network = net.seven_pipe_network()
        table = json.loads((HERE / "demand_digitized.json").read_text(encoding="utf-8"))
        demand = lambda t: float(np.interp(t, table["t"], table["q"], left=0.0,  # noqa: E731
                                           right=table["q"][-1]))
        transient = net.moc_transient(network, demand, t_end=0.6, reaches=40)
        errors = {}
        for elements in (1, 3):
            system = net.ewc_system(network, elements)
            from scipy.integrate import solve_ivp
            steady = net.steady_state(network, 0.0)
            flows0 = np.array([steady["flows"][e["pipe"]] for e in system.elements])
            heads0 = np.array([steady["heads"].get(entry["node"], 49.0) for entry in system.nodes])
            m = len(system.elements)

            def rhs(t, y, system=system, m=m):  # bind the loop's system and count
                return np.concatenate(net.ewc_rhs(system, network, y[:m], y[m:], demand(t)))
            solution = solve_ivp(rhs, (0.0, 0.6), np.concatenate([flows0, heads0]), method="LSODA",
                                 rtol=1e-8, atol=1e-10, max_step=5e-4, t_eval=transient.time)
            index = system.node_head_index[3]
            reference = transient.heads[3]
            predicted = solution.y[m + index]
            errors[elements] = np.sqrt(np.sum((predicted - reference) ** 2) / np.sum(reference ** 2))
        self.assertLess(errors[3], errors[1])


class DemandDigits(unittest.TestCase):
    def test_the_digitised_demand_starts_closed_and_stays_in_the_papers_range(self):
        table = json.loads((HERE / "demand_digitized.json").read_text(encoding="utf-8"))
        flows = np.array(table["q"])
        times = np.array(table["t"])
        self.assertAlmostEqual(float(np.interp(0.0, times, flows, left=0.0)), 0.0, places=3)
        self.assertLess(flows.min(), 0.005)
        self.assertLess(flows.max(), 0.026)       # the axis of Fig. 2b stops at 0.025
        self.assertGreater(flows.max(), 0.020)    # and the curve reaches its top band


if __name__ == "__main__":
    unittest.main()
