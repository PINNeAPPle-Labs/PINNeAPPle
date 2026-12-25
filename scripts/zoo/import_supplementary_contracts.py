"""Stage three exact original supplemental numerical/statistical research datasets."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

BASE = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/"
BAD = (b"/workspace/", b"/home/agent/", b"libfile_", b"HF_TOKEN", b"ghp_", b"Authorization:")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def arrays(b):
    with np.load(io.BytesIO(b), allow_pickle=False) as f:
        return dict(f)


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15)


def load(root, q):
    f = next((root / str(q)).glob("*.zip"))
    c = json.loads(next((root / str(q)).glob("catalog*.json")).read_text())
    digest = sha(f.read_bytes())
    assert digest == (c.get("archive", {}).get("sha256") or c["final_archive_sha256"])
    with zipfile.ZipFile(f) as z:
        out = {
            n: z.read(n)
            for n in z.namelist()
            if not n.endswith("/")
            and (n.startswith("campaign/") or n.startswith("source/") or n == "ATTRIBUTION.txt")
        }
    for m in c["files"]:
        assert len(out[m["name"]]) == m["bytes"] and sha(out[m["name"]]) == m["sha256"]
    assert all(not any(t in v for t in BAD) for v in out.values())
    return c, out, digest, json.loads(out["campaign/report.json"])


def metadata(
    out,
    name,
    pr,
    c,
    evidence,
    digest,
    normal,
    splits,
    title,
    desc,
    verification,
    license="Apache-2.0",
    extra=None,
):
    dest = out / "assets/datasets" / name
    dest.mkdir(parents=True)
    np.savez_compressed(dest / "data.npz", **normal)
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in evidence.items():
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    source = BASE + str(pr)
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.supplementary_contract/1",
            "members": members,
            "source_pr": source,
            "source_commit": c["source_commit"],
            "source_archive_sha256": digest,
            "original_member_hashes": {m["name"]: m["sha256"] for m in c["files"]},
            "original_report_verdict": json.loads(evidence["campaign/report.json"])["status"],
            "license": license,
            "publication_blockers": [],
            "trained_neural_model": False,
        },
    )
    if extra:
        for key, value in extra.pop("assets", {}).items():
            np.savez_compressed(dest / key, **value)
    columns = {}
    for k, a in normal.items():
        key = k.split("__", 1)[1]
        columns[key] = {
            "unit": "1" if pr != 4001 else "original UCI feature units" if key == "X" else "1",
            "dtype": str(a.dtype),
            "description": "Original independently archived numerical/statistical field, identity or metric",
        }
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": source,
        "source_commit": c["source_commit"],
        "title": title,
        "description": desc,
        "license": license,
        "source": source,
        "citation": source,
        "verification": verification,
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical" if pr != 4001 else "statistical"],
        "hf_repo": "PINNeAPPle-Labs/" + name.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original groups, no neural training; see respective original protocol and evidence",
        "columns": columns,
        "publication_blockers": [],
        "production_approved": False,
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    if extra:
        entry.update(extra)
    return entry


def tgv(root, out):
    c, e, digest, r = load(root, 158)
    assert r["status"] == "REJECT"

    def dx(a, h):
        return (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1)) / (2 * h)

    def dy(a, h):
        return (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0)) / (2 * h)

    def lap(a, h):
        return (
            np.roll(a, -1, 0) + np.roll(a, 1, 0) + np.roll(a, -1, 1) + np.roll(a, 1, 1) - 4 * a
        ) / h**2

    def exact(x, y, t):
        d = np.exp(-0.02 * t)
        return np.stack(
            (
                -np.cos(x) * np.sin(y) * d,
                np.sin(x) * np.cos(y) * d,
                -(np.cos(2 * x) + np.cos(2 * y)) * d * d / 4,
            ),
            axis=-1,
        )

    cols = {}
    for row in r["native"]:
        n = row["n"]
        a = arrays(e[f"campaign/native_n{n}.npz"])
        w = a["omega"]
        p = a["uvp"]
        ref = a["exact_uvp"]
        h = 2 * np.pi / n
        assert w.shape == (21, n, n) and p.shape == (21, 3, n, n)
        nref = np.asarray([np.moveaxis(exact(a["x"], a["y"], t), -1, 0) for t in a["t"]])
        np.testing.assert_allclose(ref, nref, rtol=1e-10, atol=1e-12)
        ke = np.mean(p[:, 0] ** 2 + p[:, 1] ** 2, axis=(1, 2)) / 2
        en = np.mean(w * w, axis=(1, 2)) / 2
        np.testing.assert_allclose(ke, a["kinetic_energy"], rtol=1e-13)
        np.testing.assert_allclose(en, a["enstrophy"], rtol=1e-13)
        p_res = []
        for u, v, p0 in p:
            q = -(dx(u, h) ** 2 + 2 * dy(u, h) * dx(v, h) + dy(v, h) ** 2)
            q -= q.mean()
            p_res.append(rel(lap(p0, h), q))
        vals = {
            "velocity_l2": rel(p[:, :2], ref[:, :2]),
            "pressure_l2": rel(p[:, 2], ref[:, 2]),
            "semidiscrete_l2": rel(w, a["semidiscrete_omega"]),
            "divergence": max(np.max(abs(dx(b[0], h) + dy(b[1], h))) for b in p),
            "pressure_poisson_l2": max(p_res),
            "circulation": np.max(abs(w.mean((1, 2)))),
            "gauge": np.max(abs(p[:, 2].mean((1, 2)))),
            "enstrophy_growth": max(0, np.diff(en).max()),
            "kinetic_growth": max(0, np.diff(ke).max()),
            "kinetic_decay_error": abs(ke[-1] / ke[0] - np.exp(-0.04)),
        }
        for k, v in vals.items():
            np.testing.assert_allclose(v, row[k], rtol=1e-10, atol=1e-12)
        for k in ("n", "velocity_l2", "pressure_l2", "kinetic_decay_error"):
            cols.setdefault(k, []).append(row[k])
    for k, v in r["spatial_orders"].items():
        np.testing.assert_allclose(np.log2(r["native"][-2][k] / r["native"][-1][k]), v, rtol=1e-9)
    a = arrays(e["campaign/original_protocol.npz"])
    p = r["original_protocol"]
    train = {tuple(b) for b in np.concatenate((a["X_col"], a["X_bc"], a["X_ic"]))}
    for key, outkey in (
        ("X_eval", "eval_exact_tuple_overlap"),
        ("X_extra", "extra_exact_tuple_overlap"),
    ):
        assert sum(tuple(v) in train for v in a[key]) == p[outkey]
    for x, y, key in (
        ("X_eval", "Y_eval", "exact_eval_relative"),
        ("X_bc", "Y_bc", "boundary_relative"),
        ("X_ic", "Y_ic", "ic_relative"),
    ):
        np.testing.assert_allclose(
            rel(exact(*a[x].astype(float).T), a[y]), p[key], rtol=1e-8, atol=1e-12
        )
    name = "campaign_abstract_tgv_arena_contract_data"
    normal = {"reference__" + k: np.asarray(v) for k, v in cols.items()}
    return name, metadata(
        out,
        name,
        3999,
        c,
        e,
        digest,
        normal,
        {
            "reference": {
                "n": 4,
                "description": "Four actual mathematical numerical mesh levels; original heterogeneous fields and original coordinate tuples in evidence",
            }
        },
        "Original dimensionless Arena Taylor-Green protocol audit",
        "Four actual periodic-grid reference solves and four temporal-order diagnostics, original collocation/boundary/initial/evaluation tuples. Distinct from prior translated parameterized study; no learned model or CFD device.",
        "Original REJECT 46/3/2NR; exact native field, analytical and original sample metrics replayed. Zero exact tuple overlap is not independent realization holdout.",
    )


def duffing(root, out):
    c, e, digest, r = load(root, 182)
    assert r["status"] == "REVIEW"
    rows = r["cases"]
    assert len(rows) == 16
    for m in rows:
        a = arrays(e[f"campaign/case_{m['id']:02d}.npz"])
        alpha, beta = (m["params"][k] for k in ("alpha", "beta"))
        errors = []
        drifts = []
        for tag, n in (("0p02", 1000), ("0p01", 2000), ("0p005", 4000)):
            s = a["state_" + tag]
            ref = a["reference_" + tag]
            assert s.shape == ref.shape == (n, 2)
            x, v = s.T
            energy = v * v / 2 + alpha * x * x / 2 + beta * x**4 / 4
            np.testing.assert_allclose(energy, a["energy_" + tag], rtol=1e-13, atol=1e-15)
            errors.append(rel(s, ref))
            drifts.append(np.max(abs(energy - energy[0])) / energy[0])
        np.testing.assert_allclose(errors, m["errors"], rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(drifts, m["energy_drifts"], rtol=1e-8, atol=1e-15)
        np.testing.assert_allclose(np.log2(errors[-2] / errors[-1]), m["fine_order"], rtol=1e-10)
    a = arrays(e["campaign/harmonic.npz"])
    np.testing.assert_allclose(rel(a["state"], a["exact"]), r["harmonic_error"], rtol=1e-10)
    a = arrays(e["campaign/default.npz"])
    np.testing.assert_array_equal(a["X"], np.column_stack((a["x"], a["v"])))
    assert len(a["t"]) == r["default_count"] == 2000
    cols = {k: np.asarray([m["params"][k] for m in rows]) for k in ("alpha", "beta", "x0", "v0")}
    cols.update(
        {k: np.asarray([m[k] for m in rows]) for k in ("errors", "energy_drifts", "fine_order")}
    )
    normal = {"reference__" + k: v for k, v in cols.items()}
    name = "campaign_abstract_duffing_contract_data"
    return name, metadata(
        out,
        name,
        4000,
        c,
        e,
        digest,
        normal,
        {
            "reference": {
                "n": 16,
                "description": "Original 16 independently parameterized mathematical cases, full trajectories in evidence",
            }
        },
        "Original dimensionless Duffing numerical dataset contract",
        "Sixteen dimensionless initial conditions/coefficient groups, actual RK4 and DOP853 numerical arrays over three time resolutions (48 each), independent harmonic exact check and original default data.",
        "Original REVIEW 50/0/2NR; exact original native/reference trajectory errors, energy and harmonic comparison replayed. No model or physical validation.",
    )


def wine(root, out):
    c, e, digest, r = load(root, 194)
    assert r["status"] == "REJECT"
    normal = {}
    splits = {}
    coef = {}
    for m in r["rows"]:
        variant = m["variant"]
        a = arrays(e[f"campaign/{variant}_audit.npz"])
        x = a["X"]
        y = a["y"]
        t = a["train"]
        dv = a["dev"]
        lk = a["locked"]
        g = a["groups"]
        source = np.genfromtxt(
            io.BytesIO(e[f"source/winequality-{variant}.csv"]), delimiter=";", skip_header=1
        )
        np.testing.assert_array_equal(x, source[:, :11])
        np.testing.assert_array_equal(y, source[:, 11])
        _, groups = np.unique(x.astype(np.float32), axis=0, return_inverse=True)
        np.testing.assert_array_equal(groups, g)
        order = np.random.default_rng(194).permutation(np.unique(g))
        n = len(order)
        parts = np.split(order, [int(0.7 * n), int(0.85 * n)])
        assert not (set(g[t]) & set(g[dv]) or set(g[t]) & set(g[lk]) or set(g[dv]) & set(g[lk]))
        for part, ids in zip(parts, (t, dv, lk), strict=True):
            np.testing.assert_array_equal(np.flatnonzero(np.isin(g, part)), ids)
        assert list(map(len, (t, dv, lk))) == m["split_counts"]
        mean = x[t].mean(0)
        scale = x[t].std(0)
        ym = y[t].mean()
        Z = (x[t] - mean) / scale
        w = np.linalg.solve(Z.T @ Z + np.eye(11), Z.T @ (y[t] - ym))
        pred = (x - mean) / scale @ w + ym
        for k, v in (
            ("feature_mean", mean),
            ("feature_scale", scale),
            ("target_mean", ym),
            ("ridge_coefficients", w),
            ("predictions", pred),
        ):
            np.testing.assert_allclose(v, a[k], rtol=1e-12, atol=1e-12)
        idx = np.random.default_rng(42).permutation(len(x))
        ntr = min(1200, int(0.8 * len(x)))
        ev = idx[ntr : ntr + min(900, len(x) - ntr)]
        cross = np.isin(g[ev], g[idx[:ntr]])
        np.testing.assert_array_equal(cross, a["legacy_eval_duplicate"])
        assert cross.sum() == m["legacy_eval_rows_with_duplicate_train_features"]
        for role, ids in (("train", t), ("dev", dv), ("locked", lk)):
            k = f"{variant}_{role}"
            splits[k] = {
                "n": len(ids),
                "description": "Original deterministic feature-group-disjoint statistical audit split",
            }
            for col, v in {
                "X": x[ids],
                "y": y[ids],
                "group_id": g[ids],
                "original_row": ids,
                "ridge_prediction": pred[ids],
                "mean_prediction": np.full(len(ids), ym),
            }.items():
                normal[k + "__" + col] = v
            if role != "train":
                for fit, p in (("ridge", pred[ids]), ("baseline", np.full(len(ids), ym))):
                    err = p - y[ids]
                    vals = {
                        "mae": abs(err).mean(),
                        "rmse": np.sqrt((err**2).mean()),
                        "r2": 1 - (err**2).sum() / ((y[ids] - y[ids].mean()) ** 2).sum(),
                    }
                    for metric, v in vals.items():
                        np.testing.assert_allclose(v, m[fit][role][metric], rtol=1e-12, atol=1e-12)
        for k in ("feature_mean", "feature_scale", "target_mean", "ridge_coefficients"):
            coef[variant + "_" + k] = a[k]
    name = "campaign_uci_wine_quality_grouped_audit_data"
    attribution = "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository. DOI https://doi.org/10.24432/C56S3T. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Original CSVs unchanged; transformed numerical matrix, feature grouping, split and baseline metrics are this audit's derivatives."
    return name, metadata(
        out,
        name,
        4001,
        c,
        e,
        digest,
        normal,
        splits,
        "UCI wine quality grouped statistical regression audit",
        "Actual original CC BY 4.0 observational red/white samples (1599/4898), labels unchanged. Disjoint duplicate-feature groups, fixed train-only ridge and mean coefficients, historical row leakage explicitly retained. Statistical audit only, no physical simulation or neural model.",
        "Original REJECT from legacy row-split duplicate leakage; current declared group split has zero overlap. Exact original data, group split, coefficients, predictions and metrics replayed. No canonical official split or physical validation.",
        "cc-by-4.0",
        {
            "assets": {"baseline.npz": coef},
            "inference_artifact": "baseline.npz",
            "citation": attribution,
            "source": "https://archive.ics.uci.edu/dataset/186/wine%2Bquality",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    entries = dict(fn(a.root, a.out) for fn in (tgv, duffing, wine))
    dump(a.out / "manifest.fragment.json", {"models": {}, "datasets": entries})
    print("verified supplementary entries", list(entries))
