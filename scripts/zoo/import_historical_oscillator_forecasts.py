"""Stage archived mathematical oscillator and strictly historical time series."""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

FX_SOURCE_SHA = "68349ef41ecc0cf35fa00ba0d9d63ec93b45a5182c37d2bb9a368fcd654bfeaa"
SUN_SOURCE_SHA = "f67889b1d9002cd5227f0e0ef54e35b419cdd85a31279adef6f73fb41e5c0a9b"
CASES = {
    114: (
        "campaign_stochastic_oscillator_forecast",
        "external_stochastic_oscillator_forecast",
        3953,
        "efbc1427f7d0fcd9b24eb8cb7b7eb3bc65ba6d31",
        "befaaeaf1fac454a75c50b9c48fb24edc712951c",
        "5569ad084c5c810c6680a2b05290b1d16319e461952b74e33a81d7ad40dc2c11",
        "2abac0ad9bfcdee226706a3300322e23821ab3c4e2127074740dfa2dd5fda624",
        6727,
        11417,
        (1, 2, 4, 8, 16, 32, 64),
        "Dimensionless mathematical stochastic oscillator",
    ),
    115: (
        "campaign_sunspots_historical_forecast",
        "external_historical_sunspots_forecast",
        3954,
        "95726ca516e6a9f47631668aedd6b56e2b5fef3f",
        "677b2f5e7419c04db7094f7bf066f9c4c33a58f4",
        "93fdf245ae9c0c641cb9c2f4522345304e96c7d510bd217d8c59ef468482ea30",
        "cf15e73aa327e377232acc21496c7d3423bc74ea48c2ef6249df9aeb528e35ce",
        276,
        9231,
        (1, 2, 4, 5),
        "Historical public-domain NOAA sunspot numbers",
    ),
    116: (
        "campaign_fx_historical_forecast",
        "external_historical_fx_forecast",
        3955,
        "358b64264bbeb6c8f7e4083c8e75e340945e62ba",
        "5276cf476bedebe1a730e61d7b9755c7dbba1287",
        "a5d169fcb0ac9be69145d3bd00c44bb8d501f2cbc97a11caee2c5f046ef3c37e",
        "1f22ccba044a9cf3898aba8d1c34964eef61771a96f433c15bedc9ae818cfac2",
        6597,
        11617,
        (1, 2, 5, 10, 20),
        "Historical DEXUSEU log-difference retrospective audit",
    ),
}


def build(number, compact, native, original_source, stage):
    import torch
    from torch import nn

    name, adapter, prnum, source, final, cp_sha, raw_sha, params, seed, horizons, title = CASES[
        number
    ]
    ds = name + "_data"
    pr = f"https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/{prnum}"
    original = read_zip(compact)
    if number == 115:
        raw = original["dataset.npz"]
        source_raw = native.read_bytes()
        assert sha(source_raw) == SUN_SOURCE_SHA and source_raw == original["sunspots.csv"]
        for key, digest in json.loads(original["sha256.json"]).items():
            assert sha(original[key]) == digest
    else:
        raw = read_zip(native)["data.npz"]
        assert original["data.npz"] == raw
    cp = original["model.pt"]
    assert sha(raw) == raw_sha and sha(cp) == cp_sha
    d = arrays(raw)
    report = json.loads(original["report.json" if number == 115 else "model_card.json"])
    assert report.get("status", report.get("decision")) == "REJECT"
    cpstate = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    config = {"adapter": adapter, "original_verification": {"research_verdict": "REJECT"}}
    metrics = {}
    units = "1" if number != 116 else "%"
    data_license = "apache-2.0"
    lineage = {"original_data_sha256": raw_sha, "original_checkpoint_sha256": cp_sha}
    if number == 115:
        values = np.loadtxt(io.BytesIO(source_raw), delimiter=",", skiprows=1)
        assert values.shape == (309, 2)
        np.testing.assert_array_equal(values[:, 0].astype(int), d["year"])
        np.testing.assert_array_equal(values[:, 1], d["value"])
        assert np.array_equal(d["year"], np.arange(1700, 2009))
        inputs = [f"obs_{i:02d}" for i in range(12)]
        outputs = [f"future_h{h}" for h in horizons]
        norm = arrays(original["normalizers.npz"])
        config["normalizers"] = {k: v.tolist() for k, v in norm.items()}
        assert float(norm["center"]) == float(d["value"][d["year"] <= 1889].mean())
        assert float(norm["scale"]) == float(d["value"][d["year"] <= 1889].std())
        net = nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, 4))
        net.load_state_dict(cpstate["state_dict"], strict=True)
        net.eval()
        data_license = "public-domain"
        lineage.update(
            source_csv_sha256=SUN_SOURCE_SHA,
            source_url=report["source_url"],
            source_attribution=report["source_license"],
        )
        blocks = {"train": (1700, 1889), "dev": (1890, 1949), "locked": (1950, 2008)}
        for h, v in report["metrics"].items():
            for k, val in v["rmse"].items():
                metrics[f"locked/h{h}_rmse_{k}"] = val
            metrics[f"locked/h{h}_coverage"] = v["coverage"]
            metrics[f"locked/h{h}_bias"] = v["model_bias"]
        notes = [
            "Original REJECT, negative outputs preserved; all choices before locked backtest.",
            "Historical empirical statistical backtest, no prospective prediction or physical validation.",
            "Original NOAA NGDC public-domain source via statsmodels v0.14.4, exact CSV included.",
        ]
        architecture = "12→16→4 GELU MLP"
    else:
        assert report["sha256"] == {"dataset": raw_sha, "checkpoint": cp_sha}
        inputs = [f"obs_{i:02d}" for i in range(32)]
        outputs = [
            f"future_h{h}" if number == 114 else f"historical_logdiff_h{h}" for h in horizons
        ]
        config["validation_radius"] = report["validation_radius"]
        architecture = f"32→64→64→{len(horizons)} tanh MLP"
        if number == 114:
            assert d["state"].shape == (20, 512, 2) and d["obs"].shape == (20, 512)
            assert float(d["noise_scale"]) == float(0.1 * d["state"][:12, :, 0].std())
            config["observation_scale"] = report["observation_scale"]
            notes = [
                "Original REJECT: known-law and ridge beat all seven locked horizons.",
                "Original 6 callable PASS/4 NOT RUN not physical validation.",
                "Development-only empirical intervals; no guarantee.",
            ]
        else:
            source_raw = original_source.read_bytes()
            assert sha(source_raw) == FX_SOURCE_SHA
            rows = [
                (row[0], float(row[2]))
                for row in csv.reader(io.StringIO(source_raw.decode("utf-8")))
                if len(row) == 3
                and row[1] == "Euro"
                and row[2] not in ("", ".")
                and row[0] <= "2024-12-31"
            ]
            dates = np.array([r[0] for r in rows], dtype="U10")
            values = np.array([r[1] for r in rows])
            # Verify exact original historical snapshot subset, not future/live data.
            np.testing.assert_array_equal(d["dates"], dates)
            np.testing.assert_array_equal(d["values"], values)
            assert len(dates) == 6520 and dates[0] == "1999-01-04" and dates[-1] == "2024-12-31"
            blocks = {
                "train": ("1999-01-01", "2014-12-31"),
                "dev": ("2015-01-01", "2019-12-31"),
                "locked": ("2020-01-01", "2024-12-31"),
            }
            data_license = "ODC-PDDL-1.0"
            lineage.update(
                source_csv_sha256=FX_SOURCE_SHA,
                source_commit="c023dd8b8f879610641a7391c0394c3bbb42d0f7",
                source_url="https://fred.stlouisfed.org/series/DEXUSEU",
                source_attribution="Board of Governors H.10 via FRED DEXUSEU; pinned datasets/exchange-rates public-domain ODC-PDDL-1.0 snapshot",
                historical_cutoff="2024-12-31",
                prior_source_exposure=True,
                full_source_csv_redistributed=False,
            )
            notes = [
                "Original REJECT: zero, mean and ridge beat every locked historical horizon.",
                "Retrospective software audit of previously exposed historical source, not newly unseen or economic validation.",
                "No current/feed/prospective prediction, trading or investment advice; no returns/gains claim.",
                "Exact source subset preserved and full original source SHA recorded; unrelated other-country/current rows not redistributed.",
            ]
        for role, v in report["metrics"].items():
            for i, h in enumerate(horizons):
                metrics[f"{role}/rmse_h{h}"] = v["rmse"]["model"][i]
                metrics[f"{role}/coverage_h{h}"] = v["coverage"][i]
                if number == 114:
                    metrics[f"{role}/known_law_rmse_h{h}"] = v["rmse"]["known_law"][i]
    normal, splits = {}, {}
    for role, groups in (
        ("train", list(range(12))),
        ("dev", list(range(12, 16))),
        ("locked", list(range(16, 20))),
    ):
        if number == 114:
            assert d[role].tolist() == groups
            origins = np.array([(g, t) for g in groups for t in range(31, 512 - max(horizons), 2)])
            x = np.array([d["obs"][g, t - 31 : t + 1] for g, t in origins])
            y = np.array([d["obs"][g, t + np.asarray(horizons)] for g, t in origins])
            extra = {"trajectory_id": origins[:, 0], "origin_index": origins[:, 1]}
        elif number == 115:
            year, value = d["year"], d["value"]
            lo, hi = blocks[role]
            idx = [
                t
                for t in range(11, len(year) - max(horizons))
                if year[t - 11] >= lo and year[t + max(horizons)] <= hi
            ]
            x = np.array([value[t - 11 : t + 1] for t in idx])
            y = np.array([value[t + np.asarray(horizons)] for t in idx])
            origin = year[idx]
            extra = {"origin_year": origin}
            for k, v in (("x", x), ("y", y), ("origin", origin)):
                np.testing.assert_array_equal(d[f"{role}_{k}"], v)
            assert len(x) == report["window_counts"][role]
            if role == "dev":
                with torch.no_grad():
                    pred = net(
                        torch.as_tensor(
                            (x - float(norm["center"])) / float(norm["scale"]), dtype=torch.float32
                        )
                    ).numpy() * float(norm["scale"]) + float(norm["center"])
                np.testing.assert_array_equal(
                    np.quantile(abs(pred - y), 0.9, axis=0, method="higher"), norm["dev_halfwidth"]
                )
            if role == "locked":
                a = arrays(original["locked_predictions.npz"])
                np.testing.assert_array_equal(a["target"], y)
                np.testing.assert_array_equal(a["origin"], origin)
        else:
            begin, end = blocks[role]
            mask = (dates >= begin) & (dates <= end)
            dt = dates[mask]
            r = 100 * np.diff(np.log(values[mask]))
            idx = np.arange(31, len(r) - max(horizons), 2)
            x = np.array([r[t - 31 : t + 1] for t in idx])
            y = np.array([r[t + np.asarray(horizons)] for t in idx])
            origins = dt[idx + 1]
            extra = {"origin_date": origins}
        if number != 115:
            a = arrays(original[f"{role}_predictions.npz"])
            np.testing.assert_array_equal(a["origins"], origins)
            np.testing.assert_array_equal(a["truth"], y)
            if role == "train":
                np.testing.assert_array_equal(cpstate["mean"].numpy(), x.mean(0).astype(np.float32))
                np.testing.assert_array_equal(cpstate["std"].numpy(), x.std(0).astype(np.float32))
            if role == "dev":
                scores = np.sort(abs(a["predicted"] - y), axis=0)
                k = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * 0.9)) - 1)
                np.testing.assert_array_equal(scores[k], a["radius"])
            assert len(x) == report["metrics"][role]["windows"]
        rows = {
            **{k: x[:, i] for i, k in enumerate(inputs)},
            **{k: y[:, i] for i, k in enumerate(outputs)},
            **extra,
        }
        normal.update({f"{role}__{k}": v for k, v in rows.items()})
        splits[role] = {
            "n": len(x),
            "description": "Exact original causal observation windows within independent groups or disjoint historical blocks",
        }
    if number == 116:
        # The candidate includes only the historical relevant transformed subset.
        original.pop("data.npz", None)
    assert all(not any(t in b for t in BAD) for b in [*original.values(), raw])
    mdir = stage / "assets/models" / name
    ddir = stage / "assets/datasets" / ds
    mdir.mkdir(parents=True, exist_ok=False)
    ddir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(mdir / "config.json", config)
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        members = []
        for key, b in {**original, ("dataset.npz" if number == 115 else "data.npz"): raw}.items():
            if key == "model.pt":
                continue
            z.writestr(key, b)
            members.append({"name": key, "sha256": sha(b), "size": len(b)})
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.forecast_research/1",
            "members": members,
            "source_archives_sha256": [sha(compact.read_bytes()), sha(native.read_bytes())],
            "source_pr": pr,
            "source_commit": source,
            "final_evidence_commit": final,
            **lineage,
            "publication_blockers": [],
            "geometry": None,
            "geometry_reason": "scalar or mathematical trajectory, no CAD/mesh",
        },
    )
    tr = TrustReport(
        [
            checagem_booleana(
                "original numerical/statistical forecast qualification", False, critica=True
            ),
            checagem_booleana("independent physical qualification", None),
        ],
        model=name,
    )
    card = {
        "name": name,
        "version": "0.1.0",
        "task": title,
        "description": "Exact archived original checkpoint, no refitting.",
        "inputs": [{"name": k, "unit": units} for k in inputs],
        "outputs": [{"name": k, "unit": units} for k in outputs],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in inputs
        },
        "known_limitations": [
            *notes,
            "No physical, industrial or production qualification, no CAD/mesh.",
        ],
        "architecture": architecture,
        "architecture_config": {"input_count": len(inputs), "output_count": len(outputs)},
        "training_config": {"epochs": 80, "seed": seed, "train_only_scaling": True},
        "cost": {"trainable_parameters": params},
        "validation_metrics": metrics,
        "reference_source": "Exact original mathematical or historical reference, archived causal windows",
        "data_lineage": {
            "dataset": ds,
            **lineage,
            "original_report": report,
            "source_commit": source,
            "final_evidence_commit": final,
        },
        "provenance": {
            "solver": "original mathematical numerical or historical statistical study",
            "seed": seed,
            "library_version": "1.2.0",
            "commit": source,
            "data_hash": "sha256:" + raw_sha,
        },
        "license": "apache-2.0",
        "citation": pr,
        "tags": ["experimental", "research", "forecast"],
        "trust_report": tr.to_dict(),
    }
    dump(mdir / "model_card.json", card)

    def specs(folder):
        return {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in folder.iterdir()
        }

    common = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": pr,
        "source_commit": source,
    }
    m = {
        **common,
        "adapter": adapter,
        "dataset": ds,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "forecast"],
        "guard_metrics": [k for k in metrics if k.startswith("locked/")][:2],
        "card_tolerance": 1e-5,
        "trust_decision": "REJECT",
        "production_approved": False,
        "hf_repo": "PINNeAPPle-Labs/" + name.replace("_", "-"),
        "repo_type": "model",
        "files": specs(mdir),
    }
    data = {
        **common,
        "title": title + " reference data",
        "description": "Original native observations and exact original causal window derivatives.",
        "license": data_license,
        "source": lineage.get("source_url", pr),
        "citation": lineage.get("source_attribution", pr),
        "verification": "Original archived numerical/statistical metrics; REJECT, no physical or prospective qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "research", "forecast"],
        "hf_repo": "PINNeAPPle-Labs/" + ds.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint source trajectory groups or strictly disjoint complete historical blocks.",
        "columns": {
            k: {
                "unit": units if k in inputs + outputs else "1",
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original source observation/target or causal origin",
            }
            for k in rows
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    print(name, cp_sha, raw_sha, splits, flush=True)
    return name, m, ds, data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("archives", nargs=7, type=Path)
    a = p.parse_args()
    fragment = {"models": {}, "datasets": {}}
    for pos in range(3):
        name, m, ds, d = build(
            114 + pos, a.archives[pos * 2], a.archives[pos * 2 + 1], a.archives[6], a.output
        )
        fragment["models"][name] = m
        fragment["datasets"][ds] = d
    dump(a.output / "manifest.fragment.json", fragment)


if __name__ == "__main__":
    main()
