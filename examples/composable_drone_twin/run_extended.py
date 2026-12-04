import subprocess,sys
from pathlib import Path
def main():
    root=Path(__file__).resolve().parent
    for script in ["run_pipeline.py","cad_drone.py"]:
        subprocess.run([sys.executable,script],cwd=root,check=True)
if __name__=="__main__":main()
