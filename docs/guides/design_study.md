# A design study as a document / Um estudo de projeto como documento

`pinneapple_autolab.study_spec` turns a study into one JSON document (`pinneapple-design-study/v1`) and runs it on any
tool. The point is that the same document is what a Studio wizard fills in, what an agent writes, what a script loads
and what a report cites — there is no second place where the study is defined.

> **State of this version.** The schema is frozen and `optimize` runs end to end. `surrogate`, `pinn`, `inverse` and
> `twin` are accepted by the schema — their fields are the same — and refused by `run_study` with
> `kind '<x>' is not implemented in pinneapple-design-study/v1 yet`. A refusal that names what is missing is worth
> more than a run that pretends.

## English

### The document

```json
{
  "format": "pinneapple-design-study/v1",
  "kind": "optimize",
  "title": "narrow the plate",
  "variables": [{"name": "width", "lower": 0.015, "upper": 0.090, "unit": "m"}],
  "evaluator": {
    "tool": "my_module:my_tool",
    "inputs": {"width": "b"},
    "outputs": {"cost": "", "stress": "Pa"},
    "conditions": {"thickness": 0.003},
    "fidelity": "reference"
  },
  "objectives": [{"name": "cost", "sense": "min"}],
  "constraints": [{"name": "stress", "upper": 1000.0, "unit": "Pa"}],
  "baseline": {"width": 0.060},
  "budget": {"max_runs": 12, "reserve_verify": 3},
  "verification": {}
}
```

| Field | Meaning |
|---|---|
| `kind` | `optimize` \| `surrogate` \| `pinn` \| `inverse` \| `twin`; only `optimize` runs in this version |
| `variables` | design variables with bounds, unit and kind (`continuous` / `integer`) |
| `evaluator.tool` | a tool id, never code: `"<module>:<symbol>"`, the form the Studio's catalog uses |
| `evaluator.inputs` | design variable → the keyword the tool takes for it; a variable with no entry is refused |
| `evaluator.outputs` | output name → unit; objectives and limits read these names |
| `evaluator.conditions` | fixed inputs every call receives; the lab never varies them |
| `objectives` | `{name, sense: min\|max, unit}` on one of the tool's outputs |
| `constraints` | `{name, lower and/or upper}`, or `lower_frac_of_baseline` / `upper_frac_of_baseline` |
| `baseline` | the measured starting design; a relative limit has no meaning without it |
| `budget` | `max_runs` (≥ 2: baseline and verification) and `reserve_verify` |

### Running it

```python
from pinneapple_autolab.study_spec import StudySpec, run_study, tool_from_catalog

spec = StudySpec.from_dict(json.loads(open("study.json").read()))
spec.validate({"my_module:my_tool": tool_from_catalog("my_module:my_tool")})   # [] means it can run

summary = run_study(spec, "runs/narrow_plate",
                    tools={"my_module:my_tool": tool_from_catalog("my_module:my_tool")})
print(summary["budget"]["used_runs"], summary["conclusion"])
```

`run_study` validates first and raises `ValueError` with the list of reasons — nothing is created on disk for a
document that cannot run. On success it writes `study.json` (the summary *and* the spec that produced it) and the
lab's ledger in `out_dir`.

### In the Flow Studio

The node `design.study` takes the document as one parameter and reports `runs_used`, `runs_allowed`, `failed_runs`,
the conclusion and the best design flattened as `best.<parameter>` and `best.<output>`.

### What each refusal means

| Reason | What to fix |
|---|---|
| `kind 'x' is not implemented in ... yet` | use `optimize`, or wait for the kind |
| `evaluator names tool 'x', which was not supplied` | pass it in `tools`, or fix the id |
| `objective 'x' is not an output of the tool` | the name must be one of `evaluator.outputs` |
| `evaluator.inputs does not map [...]` | every variable needs a keyword, or it never reaches the tool |
| `baseline does not name [...]` | the lab starts from a measured design |
| `constraint 'x' is relative to the baseline, and the baseline has no 'x' value` | measure the baseline output first |

## Português

`pinneapple_autolab.study_spec` transforma um estudo num documento JSON (`pinneapple-design-study/v1`) e o executa
sobre qualquer ferramenta. O mesmo documento é o que o assistente do Studio preenche, o que um agente escreve e o que
um relatório cita — não existe um segundo lugar onde o estudo está definido.

Nesta versão o esquema está congelado e `optimize` roda de ponta a ponta; `surrogate`, `pinn`, `inverse` e `twin` são
aceitos pelo esquema e **recusados** por `run_study` com o motivo. A recusa que nomeia o que falta vale mais que uma
execução que finge.

```python
from pinneapple_autolab.study_spec import StudySpec, run_study, tool_from_catalog

spec = StudySpec.from_dict(documento)
razoes = spec.validate({"modulo:ferramenta": tool_from_catalog("modulo:ferramenta")})
if razoes:
    raise SystemExit("\n".join(razoes))
resumo = run_study(spec, "runs/placa_estreita", tools={"modulo:ferramenta": tool_from_catalog("modulo:ferramenta")})
print(resumo["budget"]["used_runs"], resumo["conclusion"])
```

No Flow Studio, o nó `design.study` recebe o documento num parâmetro e devolve `runs_used`, `runs_allowed`,
`failed_runs`, a conclusão e o melhor projeto achatado como `best.<parâmetro>` e `best.<saída>`.
