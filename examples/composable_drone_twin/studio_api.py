"""Standalone adapter for Studio; no deployment or authentication implied."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from flight6dof import Flight
from rotor_inference import RotorSurrogate
import json
ROOT=Path(__file__).resolve().parent
app=FastAPI(title="CHORDIQ Drone Twin",version="0.2")
class Scenario(BaseModel):
    command:list[float]=Field(min_length=4,max_length=4)
    wind:list[float]=Field(default_factory=lambda:[0,0,0],min_length=3,max_length=3)
    seconds:float=Field(default=2,gt=0,le=10)
    surrogate:bool=False
@app.get("/manifest")
def manifest():
    return json.loads((ROOT/"components.json").read_text())
@app.post("/simulate")
def simulate(s:Scenario):
    try:
        model=RotorSurrogate(ROOT/"artifacts/rotor.pt") if s.surrogate else None
        f=Flight(rotor_model=model);f.omega=f.hover_command()
        frames=[]
        for i in range(int(s.seconds/.005)):
            state=f.step(s.command,wind=s.wind)
            if i%4==0:frames.append(dict(t=(i+1)*.005,**state))
        return {"status":"experimental","reference":"synthetic","frames":frames}
    except (ValueError,OSError) as e:raise HTTPException(422,str(e)) from e
@app.get("/verification")
def verification():
    p=ROOT/"artifacts/trust.json"
    if not p.exists():raise HTTPException(404,"Training not executed")
    return json.loads(p.read_text())
if (ROOT/"artifacts").is_dir(): app.mount("/artifacts",StaticFiles(directory=ROOT/"artifacts"),name="artifacts")
