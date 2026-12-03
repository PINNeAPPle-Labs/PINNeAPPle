"""Rebuild scientific maps against the authors' original data (no interpolated cells)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run import DEV_IDS, TEST_IDS, POD, load, neural

PAPER_CASE = 1601


def scale_plot(figure, axes, nodes, data, title, cmap, lo, hi, label):
    y, z = nodes[:, 1].astype(float), nodes[:, 2].astype(float)
    y = (y - (y.min() + y.max()) / 2) * 1000
    z = (z - (z.min() + z.max()) / 2) * 1000
    if not (np.ptp(y) > 0 and np.ptp(z) > 0 and len(data) == len(y)):
        raise ValueError("invalid mid-plane coordinate or field shape")
    plot = axes.scatter(z, y, c=data, cmap=cmap, vmin=lo, vmax=hi, s=3.2, linewidths=0)
    axes.set_title(title, fontweight="bold", loc="left", pad=5)
    axes.set_ylabel("Y (mm)")
    axes.set_aspect("equal", adjustable="box")
    axes.set(xlim=(-105, 105), ylim=(-37, 39), xticks=(-100, -50, 0, 50, 100), yticks=(-20, 0, 20))
    figure.colorbar(plot, ax=axes, fraction=.040, pad=.021).set_label(label)


def figure_base(count, title, subtitle, bottom):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#10243b",
                         "axes.edgecolor": "#8295a6"})
    fig, axes = plt.subplots(count, 1, figsize=(8.0, 2.72 * count + 1.25))
    fig.subplots_adjust(left=.115, right=.89, top=.84 if count==2 else .87, bottom=.18 if count==2 else .11, hspace=.39)
    fig.text(.10, .958, title, fontsize=19, weight="bold", va="top")
    fig.text(.10, .913, subtitle, fontsize=10.5, color="#405a73", va="top")
    fig.text(.10, .036, bottom, fontsize=9, color="#405a73", va="bottom")
    return fig, axes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--mode", choices=["single", "full"], required=True)
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, nodes, _ = load(a.dataset, DEV_IDS)
    test_ids = [PAPER_CASE] if a.mode == "single" else TEST_IDS
    q, t, test_nodes, _ = load(a.dataset, test_ids)
    np.testing.assert_array_equal(nodes, test_nodes)
    pod = POD(r=4).fit(torch.from_numpy(y))
    basis, mean = pod.basis_.numpy(), pod.mean_.numpy()
    z = (y - mean) @ basis
    sx, sz = x.std(0), z.std(0)
    xx, qq = (x - x.mean(0))/sx, (q - x.mean(0))/sx
    zz = (z - z.mean(0))/sz
    net, _ = neural(xx, zz, 42)
    with torch.no_grad():
        pred = (net(torch.tensor(qq, dtype=torch.float32)).numpy()*sz+z.mean(0)) @ basis.T + mean
    error = np.abs(pred-t)
    if a.mode == "single":
        low = min(pred.min(),t.min())
        high = max(pred.max(),t.max())
        fig, axes = figure_base(3, "Temperatura na placa fria de dois chips",
            "Caso 1601, correspondente à Fig. 7 de Curl & Hu • plano central YZ",
            f"PINNeAPPle: MAE {error.mean():.2f} K; máximo {error.max():.2f} K.\n"
            "Artigo (Tabela 6): MAE 1,53 K; máximo 8,85 K. Dados: 10.5061/dryad.k0p2ngfp5.")
        scale_plot(fig, axes[0], nodes, pred[0], "A  Predição PINNeAPPle POD-NN", "jet", low, high, "T (K)")
        scale_plot(fig, axes[1], nodes, t[0], "B  Referência CFD dos autores", "jet", low, high, "T (K)")
        scale_plot(fig, axes[2], nodes, error[0], "C  Erro absoluto", "hot", 0, np.ceil(max(error.max(),8.849)), "|Erro| (K)")
        axes[2].set_xlabel("Z (mm)")
        name = "Placa-fria-Fig7-caso-1601.png"
        print(f"case 1601 MAE={error.mean():.6f} MAX={error.max():.6f}")
    else:
        assert len(test_ids) == 400
        d = np.c_[np.ones(len(xx)), xx]
        coefficients = np.linalg.solve(d.T @ d + np.diag([0., *([1e-3]*6)]), d.T @ zz)
        ridge = ((np.c_[np.ones(len(qq)), qq]@coefficients)*sz+z.mean(0))@basis.T+mean
        ridge_error = np.abs(ridge-t)
        high = np.ceil(max(error.mean(0).max(), ridge_error.mean(0).max()))
        fig, axes = figure_base(2, "Onde os modelos mais erram",
            "Média por nó nos 400 casos de CFD de teste • comparação com a Fig. 8",
            "Ambos os painéis usam a mesma escala. Pontos originais de CFD, sem interpolação.\n"
            "Dados: Curl & Hu, 10.5061/dryad.k0p2ngfp5. Não é validação experimental.")
        scale_plot(fig, axes[0], nodes, error.mean(0), f"A  POD-NN PINNeAPPle • MAE global {error.mean():.2f} K", "hot", 0, high, "MAE (K)")
        scale_plot(fig, axes[1], nodes, ridge_error.mean(0), f"B  POD + ridge • MAE global {ridge_error.mean():.2f} K", "hot", 0, high, "MAE (K)")
        axes[1].set_xlabel("Z (mm)")
        name = "Placa-fria-Fig8-erro-medio-400-casos.png"
        print(f"400 cases, POD-NN MAE={error.mean():.6f} RMSE={np.sqrt((error**2).mean()):.6f}")
    fig.savefig(a.out/name, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
