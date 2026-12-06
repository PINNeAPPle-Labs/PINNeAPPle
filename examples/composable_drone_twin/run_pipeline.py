import subprocess,sys
from pathlib import Path
def main():
    root=Path(__file__).resolve().parent
    for args in [["-m","unittest","discover","-v"],["train_rotor.py"],["generate_trajectory.py"]]:
        subprocess.run([sys.executable,*args],cwd=root,check=True)
if __name__=="__main__":main()
