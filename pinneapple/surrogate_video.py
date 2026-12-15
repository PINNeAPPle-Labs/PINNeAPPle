"""Export a static-scene evidence video using matplotlib and ffmpeg."""

import shutil
import subprocess
import tempfile
from pathlib import Path


def export_video(result, destination, *, duration=None, resolution=None, style="technical_report"):
    import matplotlib.pyplot as plt

    if not result.fields:
        raise ValueError("No actual prediction fields to render")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install ffmpeg before exporting")
    if style not in ("technical_report", "social_report"):
        raise ValueError("Unknown report style")
    duration = duration if duration is not None else (120 if style == "technical_report" else 45)
    w, h = resolution or ((1920, 1080) if style == "technical_report" else (1080, 1350))
    if duration <= 0 or min(w, h) <= 0 or w % 2 or h % 2:
        raise ValueError("Positive duration and even dimensions required")
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scenes = []

        def slide(title, lines):
            fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="#101827")
            fig.text(0.06, 0.93, "CHORDIQ / PINNeAPPle", color="#5eead4", fontsize=16)
            fig.text(0.06, 0.84, title, color="white", fontsize=22, weight="bold")
            for i, line in enumerate(lines):
                fig.text(0.06, 0.73 - i * 0.065, line, color="white", fontsize=13)
            fig.text(
                0.06,
                0.04,
                "Experimental evidence — no implicit industrial approval",
                color="#94a3b8",
            )
            p = root / f"{len(scenes)}.png"
            fig.savefig(p, dpi=100)
            plt.close(fig)
            scenes.append(p)

        slide(
            "Physics AI | Technical report",
            [
                "Held-out field prediction and architecture comparison",
                "Metrics and physical checks are reported independently.",
            ],
        )
        for key, value in getattr(result, "metadata", {}).items():
            slide(str(key), str(value).splitlines())
        for name, (ref, pred) in result.fields.items():
            record = next(r for r in result.records if r["architecture"] == name)
            fig, axes = plt.subplots(1, 3, figsize=(w / 100, h / 100), dpi=100)
            if h > w:
                plt.close(fig)
                fig, axes = plt.subplots(3, 1, figsize=(w / 100, h / 100), dpi=100)
            fig.patch.set_facecolor("#101827")
            fig.suptitle(
                "PINNeAPPle | CHORDIQ\n" + name.upper() + " | Analytical benchmark", color="white"
            )
            lo, hi = min(ref.min(), pred.min()), max(ref.max(), pred.max())
            for ax, field, title in zip(
                axes,
                (ref, pred, abs(ref - pred)),
                ("Reference", "Prediction", "Absolute error"),
                strict=True,
            ):
                im = ax.imshow(
                    field.T,
                    origin="lower",
                    **({} if title == "Absolute error" else dict(vmin=lo, vmax=hi)),
                )
                ax.set_title(title, color="white")
                ax.set_axis_off()
                cb = fig.colorbar(im, ax=ax)
                cb.ax.tick_params(colors="white")
            fig.text(
                0.5,
                0.025,
                f"RMSE: {record['rmse']:.5g} | {record.get('physical_status', 'NOT_EVALUATED')}",
                ha="center",
                color="white",
            )
            p = root / f"{len(scenes)}.png"
            fig.savefig(p, dpi=100)
            plt.close(fig)
            scenes.append(p)
        for record in result.records:
            lines = ["Execution: " + record["status"]]
            if "rmse" in record:
                lines.extend(
                    [
                        f"RMSE: {record['rmse']:.6g}",
                        f"Wall time: {record['seconds']:.2f} s",
                        "Native verification: " + record.get("verification", "NOT_EVALUATED"),
                        "Physical checks: " + record.get("physical_status", "NOT_EVALUATED"),
                    ]
                )
                checks = {}
                for case in record.get("physical_checks", []):
                    for c in case.get("checks", []):
                        if "value" in c:
                            old = checks.get(c["name"], (0, c["tolerance"]))
                            checks[c["name"]] = (max(old[0], c["value"]), c["tolerance"])
                lines.extend(f"{k}: max {v:.4g} / limit {t:.4g}" for k, (v, t) in checks.items())
            slide(record["architecture"].upper() + " | Evidence", lines[:9])
        slide(
            "Conclusions",
            [
                "Review the JSON report for full evidence.",
                "Physical checks do not imply industrial validation.",
                "github.com/PINNeAPPle-Labs/PINNeAPPle",
            ],
        )
        manifest = root / "frames.txt"
        manifest.write_text(
            "".join(f"file '{p.name}'\nduration {duration / len(scenes)}\n" for p in scenes)
            + f"file '{scenes[-1].name}'\n"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-vf",
                f"scale={w}:{h},fps=30",
                "-t",
                str(duration),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(destination),
            ],
            check=True,
            capture_output=True,
        )
    return destination
