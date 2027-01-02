import tempfile
import unittest

import numpy as np

import pinneapple as pp


class PhysicsQueries(unittest.TestCase):
    def test_pendulum(self):
        a = pp.ask("período do pêndulo de 100 cm a 60 graus")
        self.assertEqual(a["result"], pp.ask("pendulum 1 m at 60 deg")["result"])
        self.assertGreater(a["result"], 2*np.pi/np.sqrt(9.80665))
        np.testing.assert_allclose(a["plot"]["y"][::25], [60, -60, 60, -60, 60], atol=1e-8)

    def test_schwarzschild(self):
        a = pp.ask("luz radial 4M até 14M")
        self.assertLess(a["max_abs_error"], 1e-8)
        self.assertAlmostEqual(a["result"], 10+2*np.log(6), places=8)

    def test_domain(self):
        for q in ["pendulum 1 m at 180 deg", "luz radial 2M até 5M", "radial light 7M to 4M"]:
            with self.assertRaises(ValueError):
                pp.ask(q)

    def test_studio_process(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from pinneapple_studio.api import router
        from pinneapple_studio.runner import queue

        with tempfile.TemporaryDirectory() as tmp:
            jobs = queue(tmp)
            try:
                app = FastAPI()
                app.include_router(router(jobs), prefix="/api/studio")
                path = "/api/studio/ask"
                with TestClient(app) as client:
                    self.assertEqual(client.head(path).status_code, 204)
                    self.assertIn("canvas", client.get(path+".css").text)
                    self.assertIn("Calcular", client.get(path).text)
                    self.assertIn("fetch", client.get(path+".js").text)
                    self.assertEqual(client.post(path, json={"query": " "}).status_code, 422)
                    response = client.post(path, json={"query": "pendulo 1 m a 60 graus"})
                    self.assertEqual(response.status_code, 202)
                    job_id = response.json()["job_id"]
                    job = jobs.wait(job_id, timeout=30)
                    self.assertEqual(job["status"], "done", job.get("error"))
                    data = client.get("/api/studio/jobs/"+job_id).json()["result"]
                    self.assertEqual(data["units"], "s")
                    self.assertEqual(len(data["plot"]["x"]), 101)
                    field_job = client.post(path, json={"query": "onda 2d c=1 t=0.25"}).json()["job_id"]
                    self.assertEqual(jobs.wait(field_job, timeout=30)["status"], "done")
                    answer = client.get("/api/studio/jobs/"+field_job).json()["result"]
                    self.assertEqual(np.shape(answer["field"]), (129, 129))
                    self.assertEqual(answer["field"][64], answer["plot"]["y"])
                    for query in ("pinn completa calor alpha=0.01 t=1", "pinn calor alpha=0.01 t=1", "sindy logística",
                                  "difusividade dt=1 [10,9.06,8.21,7.44,6.74]"):
                        key = client.post(path, json={"query": query}).json()["job_id"]
                        job = jobs.wait(key, timeout=30)
                        self.assertEqual(job["status"], "done", job.get("error"))
                        data = client.get("/api/studio/jobs/"+key).json()["result"]
                        self.assertEqual(data["numerical_status"], "PASS")
                    raw = "t,x\n"+"".join(f"{i},{np.exp(-i)}\n" for i in np.linspace(0, 3, 201))
                    payload = {"query": "sindy csv", "csv_text": raw}
                    key = client.post(path, json=payload).json()["job_id"]
                    job = jobs.wait(key, timeout=30)
                    self.assertEqual(job["status"], "done", job.get("error"))
                    self.assertEqual(job["result"]["numerical_status"], "PASS")
                    payload["csv_text"] = "x"*65537
                    self.assertEqual(client.post(path, json=payload).status_code, 422)
            finally:
                jobs.stop()
