"""Export a static-scene evidence video using matplotlib and ffmpeg."""
from pathlib import Path
import shutil
import subprocess
import tempfile


def export_video(result, destination, *, duration=35, resolution=(1080,1350)):
    import matplotlib.pyplot as plt
    if not result.fields:
        raise ValueError("No actual prediction fields to render")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install ffmpeg before exporting")
    w,h = resolution
    if duration <= 0 or min(w,h)<=0 or w%2 or h%2:
        raise ValueError("Positive duration and even dimensions required")
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scenes = []
        for name,(ref,pred) in result.fields.items():
            record = next(r for r in result.records if r["architecture"]==name)
            fig, axes = plt.subplots(3,1,figsize=(w/100,h/100),dpi=100)
            fig.patch.set_facecolor("#101827")
            fig.suptitle("PINNeAPPle | CHORDIQ\n"+name.upper()+" | Analytical benchmark",color="white")
            lo,hi = min(ref.min(),pred.min()),max(ref.max(),pred.max())
            for ax,field,title in zip(axes,(ref,pred,abs(ref-pred)),("Reference","Prediction","Absolute error")):
                im=ax.imshow(field.T,origin="lower",**({} if title=="Absolute error" else dict(vmin=lo,vmax=hi)))
                ax.set_title(title,color="white")
                ax.set_axis_off()
                cb=fig.colorbar(im,ax=ax)
                cb.ax.tick_params(colors="white")
            fig.text(.5,.025,f"RMSE: {record['rmse']:.5g} | {record.get('physical_status','NOT_EVALUATED')}",ha="center",color="white")
            p=root/f"{len(scenes)}.png"
            fig.savefig(p,dpi=100)
            plt.close(fig)
            scenes.append(p)
        manifest=root/"frames.txt"
        manifest.write_text("".join(f"file '{p.name}'\nduration {duration/len(scenes)}\n" for p in scenes)+f"file '{scenes[-1].name}'\n")
        subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(manifest),"-vf",f"scale={w}:{h},fps=30","-t",str(duration),"-c:v","libx264","-pix_fmt","yuv420p",str(destination)],check=True,capture_output=True)
    return destination
