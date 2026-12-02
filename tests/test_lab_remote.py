"""The lab on a shared database: the index through PEP 249 (exercised on SQLite) and the files in object storage."""
import importlib.util
import json
import os

import pytest

from pinneapple_core.errors import NotSupported
from pinneapple_lab import Experiment, register, run
from pinneapple_lab.remote import ObjectStore, RemoteLabStore


@register
class _Remote(Experiment):
    name = "_test_remote"
    description = "A handful of samples, so the remote store has something to index and to serve."
    params = {"a": 2.0}

    def run(self, ctx):
        ds = ctx.dataset("points", description="x and y")
        for i in range(4):
            ds.add(x=float(i), y=float(ctx.params["a"] * i))
        ds.close()
        ctx.metric("slope", float(ctx.params["a"]))


@pytest.fixture()
def indexed(tmp_path):
    r = run("_test_remote", {"a": 2.0}, root=str(tmp_path / "lab"))
    assert r.status == "completed"
    lab = RemoteLabStore(f"sqlite://{tmp_path / 'index.db'}", objects="memory://lab")
    record = lab.index_run_dir(r.dir)
    return lab, r, record


def test_the_index_round_trips_on_a_shared_database(indexed):
    """The statements are the ones the Postgres path runs; here they go through SQLite, which accepts the same SQL."""
    lab, r, record = indexed
    rows = lab.runs("_test_remote")
    assert len(rows) == 1 and rows[0]["run_id"] == r.run_id
    assert rows[0]["params"] == {"a": 2.0}, "params are stored as JSON and read back parsed"
    assert rows[0]["metrics"]["slope"] == 2.0
    assert lab.status() == {"_test_remote": {"completed": 1}}
    assert lab.get(r.run_id)["dir"] == f"_test_remote/{r.run_id}"


def test_indexing_the_same_run_twice_updates_it_and_does_not_duplicate_it(indexed):
    lab, r, _ = indexed
    lab.index_run_dir(r.dir)
    assert len(lab.runs("_test_remote")) == 1
    assert len(lab.datasets("_test_remote", "points")) == 1


def test_the_run_folder_goes_to_the_object_store_and_its_samples_come_back(indexed):
    lab, r, _ = indexed
    cards = lab.datasets("_test_remote", "points")
    assert len(cards) == 1
    assert cards[0]["path"] == f"_test_remote/{r.run_id}/datasets/points"
    assert lab.objects.exists(f"_test_remote/{r.run_id}/run.json")
    assert lab.objects.exists(f"_test_remote/{r.run_id}/datasets/points/samples.jsonl")

    rows = list(lab.samples("_test_remote", "points"))
    assert len(rows) == 4
    assert rows[0]["_run_id"] == r.run_id
    assert rows[0]["param.a"] == 2.0, "the run's params travel with every sample, as in the local store"


def test_a_run_that_is_not_completed_stays_out_of_the_samples(indexed):
    lab, r, _ = indexed
    lab.index_run({"run_id": "failed-1", "experiment": "_test_remote", "params": {"a": 2.0}, "status": "failed"},
                  {}, {"points": {"name": "points", "n_samples": 4,
                                  "path": f"_test_remote/{r.run_id}/datasets/points"}})
    assert len(lab.datasets("_test_remote", "points")) == 2, "the card is indexed"
    rows = list(lab.samples("_test_remote", "points"))
    assert len(rows) == 4 and {s["_run_id"] for s in rows} == {r.run_id}, "a failed run is not served"


def test_object_storage_puts_gets_and_deletes(tmp_path):
    store = ObjectStore("memory://lab-test")
    local = tmp_path / "run"
    (local / "datasets" / "d").mkdir(parents=True)
    (local / "run.json").write_text(json.dumps({"experiment": "exp", "run_id": "r1"}))
    (local / "datasets" / "d" / "samples.jsonl").write_text("{}\n")

    assert store.put_dir(str(local)) == "exp/r1"
    assert store.exists("exp/r1/datasets/d/samples.jsonl")
    back = store.get_dir("exp/r1")
    assert os.path.exists(os.path.join(back, "run.json"))
    store.delete_dir("exp/r1")
    assert not store.exists("exp/r1")


def test_the_postgres_path_says_what_it_needs_instead_of_failing_obscurely(tmp_path):
    """Without psycopg the store refuses in one line; with it, the same code runs against the DSN it is given."""
    if importlib.util.find_spec("psycopg"):
        pytest.skip("psycopg is installed: the Postgres path is exercised by the integration test")
    with pytest.raises(NotSupported, match="psycopg"):
        RemoteLabStore("postgresql://lab@localhost/lab")


@pytest.mark.skipif(not os.environ.get("PINNEAPPLE_POSTGRES_DSN"),
                    reason="needs PINNEAPPLE_POSTGRES_DSN pointing at a Postgres server")
def test_the_same_index_on_a_real_postgres():
    """The one thing SQLite cannot prove: that these statements are accepted by Postgres. Skipped unless a DSN is
    given, because no server runs in this environment -- which is stated in the module, not glossed over."""
    lab = RemoteLabStore(os.environ["PINNEAPPLE_POSTGRES_DSN"])
    lab.index_run({"run_id": "pg-1", "experiment": "_test_pg", "params": {"k": 1}, "status": "completed"},
                  {"m": 1.5}, {})
    rows = lab.runs("_test_pg")
    assert rows and rows[0]["params"] == {"k": 1} and rows[0]["metrics"]["m"] == 1.5
