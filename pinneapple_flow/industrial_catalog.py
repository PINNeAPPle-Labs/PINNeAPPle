"""Discover actual bundled workflows without inventing execution evidence."""
import json
import unicodedata

from .gallery import BUNDLED, GROUPS

ALIASES={
 "surrogate_modeling":("surrogate","modelo substituto","treinar modelo"),
 "use_trained_model":("trained model","modelo treinado","inferencia"),
 "veriphysics_grade":("veriphysics","validacao","verification"),
 "inverse_modeling":("inverse","inverso","calibracao"),
 "equation_discovery":("equation discovery","descoberta de equacoes"),
 "model_benchmarking":("benchmark","comparar modelos"),
 "design_optimization":("optimization","otimizacao","design"),
 "reduced_order_modeling":("reduced order","ordem reduzida"),
 "multiphysics_coupling":("multiphysics","multifisica","acoplamento"),
}
DOMAINS={
 "cfd":("openfoam","cfd","fluid","fluido"),
 "structural":("calculix","fenics","structural","estrutural"),
 "terramechanics":("terramechanics","terramecanica"),
 "rover":("rover",),
 "drone":("drone","uav"),
 "robotics":("robot","robotica"),
 "submarine":("submarine","submarino"),
 "electromagnetics":("electromagnetic","eletromagnetismo","maxwell"),
 "bio":("bio","biomedical"),
 "chip":("chip","lithography","litografia"),
 "satellite":("satellite","satelite"),
 "satellite_imagery":("satellite imagery","imagem de satelite"),
 "time_series":("time series","serie temporal"),
 "extreme_climate":("extreme climate","clima extremo"),
 "digital_twin":("digital twin","gemeo digital"),
}
def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKD",s.lower()) if not unicodedata.combining(c)).replace("_"," ").replace("-"," ")

def catalog():
    entries={}
    for group,spec in GROUPS.items():
        for entry,item in spec["entries"].items():
            path=BUNDLED/(item["flow"]+".json")
            if path.is_file():
                entries[item["flow"]]={"id":item["flow"],"example":group+"/"+entry,"quick":item["quick"]}
    for path in sorted(BUNDLED.glob("*.json")):
        doc=json.loads(path.read_text())
        if not isinstance(doc,dict) or not isinstance(doc.get("nodes"),list):
            continue
        item=entries.setdefault(path.stem,{"id":path.stem,"example":None,"quick":None})
        item.update(title=doc.get("name",path.stem),description=doc.get("description",""),validation="UNCHECKED")
        searchable=normalize(path.stem+" "+str(item["title"])+" "+str(item["description"]))
        item["domains"]=[key for key,words in DOMAINS.items() if any(normalize(w) in searchable for w in words)]
    return sorted((v for v in entries.values() if "title" in v),key=lambda v:v["id"])

def recommend(description,limit=5):
    if not description.strip() or limit<1:
        raise ValueError("description and positive limit required")
    query=normalize(description)
    matches=[]
    for item in catalog():
        terms=set(ALIASES.get(item["id"],()))|{item["id"]}
        for domain in item["domains"]:
            terms.update(DOMAINS[domain])
        hits=sorted({normalize(t) for t in terms if normalize(t) in query})
        if hits:
            matches.append({**item,"matched":hits,"score":len(hits)})
    return sorted(matches,key=lambda x:(-x["score"],x["id"]))[:limit]
