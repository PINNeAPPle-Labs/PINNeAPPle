"""O SHIFT-Wing da a commercial physics-AI platform como experimento: baixar, compactar, ajustar e medir — o pipeline contra um CFD que não é nosso.

O que este módulo faz, em três passos que rodam separados:

1. :func:`build` baixa os casos do ``Wing-sample`` (oitenta e dois variantes do CRM da NASA, transônico, M = 0,5) e
   compacta cada um no que o modelo lê: a superfície como nuvem de pontos com normais e o ``Cp`` que o solver deles
   escreveu naquele ponto. Um caso cru pesa 231 MB de texto e vira ~50 kB, e o cru é apagado em seguida — os artefatos
   pesados ficam fora do repositório, em ``$PINNEAPPLE_LPM_SHIFT_WING``.
2. :func:`split` separa os casos em treino, validação e held-out **por geometria**: os variantes são corpos diferentes,
   e dividir por ponto colocaria o mesmo avião dos dois lados.
3. :func:`report` ajusta o modelo e devolve o erro held-out contra um solver que não deve nada a este repositório, ao
   lado do que uma constante ajustada no treino consegue — o número que diz se o pipeline aprendeu física ou média.

**Licença, e o que ela permite.** Todo o ``luminary-shift`` é ``cc-by-nc-4.0`` (o ``Submarine`` e o ``CCA`` são
``license:other``). O que este experimento mede é se o pipeline funciona sobre um campo de CFD alheio; o modelo que sai
daqui **não** é um produto e o cartão dele diz ``validation-only``. Para um modelo comercial, a mesma receita roda
sobre CFD nosso, que é o que as outras famílias do catálogo fazem. A regra de uso mora em
:func:`pinneapple_neural.lpm_stages.shift.require_validation_usage`, e este módulo não a contorna: ele a declara.

    PINNEAPPLE_LPM_SHIFT_WING=~/luminary-data/wing   # onde o compactado mora
    python -m benchmarks.lpm_shift_wing build --samples 82
    python -m benchmarks.lpm_shift_wing report --out ~/luminary-data/wing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

#: onde o compactado do experimento mora. Como o dataset do reservatório, é configuração e não constante: o dado pesado
#: não entra no repositório
DATA_ENV = "PINNEAPPLE_LPM_SHIFT_WING"
DEFAULT_ROOT = Path.home() / "luminary-data" / "wing"

#: o repositório de onde tudo vem, e o diretório que separa os casos dentro dele
REPO = "Wing-sample"
CASE_DIR = "OnShape_luminary_crm_version001"
SURFACE = "merged_surfaces.vtp"
SIDECARS = ("params.json", "forces.json", "metadata.json")
#: o caso já compactado, guardado ao lado do cru para que uma queda não custe o download inteiro
ROW_FILE = "compact_row.npz"

#: o campo que a família aprende. O ``Wing-sample`` traz pressão em pascal (o ``Wall Shear Stress`` está lá também,
#: mas em três componentes e com sinal): a comparação de campo é em :math:`C_p`, que é o que a literatura publica
PRESSURE = "Pressure (Pa)"


def dataset_root() -> Path:
    """``$PINNEAPPLE_LPM_SHIFT_WING`` ou ``~/luminary-data/wing``."""
    return Path(os.environ.get(DATA_ENV) or DEFAULT_ROOT)


def compact_path(root: Path | None = None) -> Path:
    return (root or dataset_root()) / "shift_wing.npz"


# ----------------------------------------------------------------------------------------------- baixar e compactar
def _token() -> str:
    """O token do Hugging Face do cache local. Os sete repositórios de CFD são gated: sem ele, 403."""
    for candidate in (Path.home() / ".cache/huggingface/token", Path.home() / ".huggingface/token"):
        if candidate.is_file():
            return candidate.read_text().strip()
    raise SystemExit("sem token do Hugging Face: os repositórios do SHIFT são gated, aceite os termos e rode "
                     "`hf auth login`")


def _case_ids(api: list[dict[str, Any]]) -> list[str]:
    """Os diretórios de caso que têm a superfície, na ordem — o mesmo critério de
    :data:`pinneapple_neural.lpm_stages.shift.CASE_SURFACE`."""
    ids = sorted({p["path"].split("/")[1] for p in api
                  if p["type"] == "file" and p["path"].startswith(f"{CASE_DIR}/")
                  and p["path"].rsplit("/", 1)[-1] == SURFACE})
    return ids


def _download(url: str, destination: Path, headers: dict[str, str], *, retries: int = 3) -> int:
    """Baixa um arquivo **atomicamente** e devolve o tamanho.

    O destino é escrito por último: o download vai para ``<arquivo>.part`` e só vira o nome final quando fecha inteiro.
    Sem isso, um ``kill`` no meio de 240 MB deixa um arquivo que ``is_file()`` considera pronto — e a compactação
    seguinte morre com "o arquivo termina dentro de um <DataArray>", que foi exatamente o que aconteceu com o caso 9.
    """
    import requests

    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(url, headers=headers, timeout=300, stream=True) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code} em {url.rsplit('/', 2)[-2]}/"
                                       f"{url.rsplit('/', 1)[-1]}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(1 << 22):
                        handle.write(chunk)
            os.replace(partial, destination)
            return destination.stat().st_size
        except Exception:                                    # noqa: BLE001 - rede: a terceira desiste
            partial.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    return 0


def _area_sample(surface: Any, n_points: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n_points`` pontos sorteados **uniformemente em área** sobre a superfície, com a pressão interpolada na face.

    Sortear vértices daria densidade proporcional à tesselação — e a malha adaptada da Luminary é mais fina onde o
    escoamento interessa, o que enviesaria a amostra para a asa. O sorteio por área devolve o corpo, não a malha.

    A pressão no ponto sai da interpolação baricêntrica dentro do triângulo sorteado, e não do vértice mais próximo:
    num bordo de fuga (onde o ``Cp`` salta de -1 para +1 em milímetros) o vizinho mais próximo devolve o lado errado.
    """
    points = np.asarray(surface.points, dtype=np.float64)
    cells = surface.cells_of(3) if 3 in surface.cells_per_shape else None
    if cells is None:
        raise ValueError("a superfície não é feita de triângulos; o sorteio por área supõe triângulos")
    a, b, c = points[cells[:, 0]], points[cells[:, 1]], points[cells[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(2.0 * area[:, None], 1e-300)

    pick = rng.choice(len(area), size=n_points, p=area / area.sum())
    u, v = rng.random(n_points), rng.random(n_points)
    fold = u + v > 1.0
    u[fold], v[fold] = 1.0 - u[fold], 1.0 - v[fold]
    sampled = a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])
    return sampled, normals[pick], (1.0 - u - v, u, v, pick)


def _numbers(payload: dict[str, Any]) -> dict[str, float]:
    """Os valores numéricos de um ``params.json``, venham eles como número ou como texto.

    A Luminary escreve a geometria em **texto** (``"AR": "9.3"``) e as condições como número. Um filtro
    ``isinstance(v, float)`` jogava fora justamente a geometria — a razão de aspecto, o enflechamento, a envergadura e a
    corda média —, e a família morria em ``'AR' is not in list`` quando ia treinar. Converter o que converte é ler o
    arquivo como ele é, não como se gostaria que fosse.
    """
    out: dict[str, float] = {}
    for key, value in payload.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def compact_case(directory: Path, n_points: int, seed: int) -> dict[str, Any]:
    """Um caso cru -> ``points``, ``normals``, ``cp`` e o resumo do que veio junto (parâmetros, forças, procedência)."""
    from pinneapple_data.ashton.vtk_xml import read_surface

    surface = read_surface(directory / SURFACE, arrays=(PRESSURE,))
    params = json.loads((directory / "params.json").read_text())
    forces = json.loads((directory / "forces.json").read_text())

    rng = np.random.default_rng(seed)
    sampled, normals, (w0, w1, w2, pick) = _area_sample(surface, n_points, rng)
    # a pressão do ponto amostrado: a média baricêntrica dos três vértices do triângulo onde ele caiu
    nodal = np.asarray(surface.point_data[PRESSURE], dtype=np.float64)
    cells = surface.cells_of(3)
    pressure = (w0 * nodal[cells[pick, 0]] + w1 * nodal[cells[pick, 1]] + w2 * nodal[cells[pick, 2]])

    q_inf = 0.5 * float(params["air_density"]) * float(params["stream_velocity"]) ** 2
    cp = (pressure - float(params["pressure"])) / q_inf

    return {"points": sampled.astype(np.float32), "normals": normals.astype(np.float32),
            "cp": cp.astype(np.float32),
            "params": _numbers(params),
            "forces": _numbers(forces),
            "provenance": {"dataset": REPO, "case": directory.name, "licence": "cc-by-nc-4.0",
                           "n_surface_points": int(surface.points.shape[0]), "n_cells": int(surface.n_cells),
                           "q_inf": q_inf, "p_inf": float(params["pressure"]),
                           "stream_velocity": float(params["stream_velocity"]),
                           "air_density": float(params["air_density"]), "seed": seed}}


def _save_row(directory: Path, row: dict[str, Any]) -> None:
    """Grava **um** caso compactado ao lado do cru, para que uma queda não custe os outros.

    O ``build`` empilha as linhas em memória e só escreve o ``.npz`` no fim; se o processo morrer na última volta, o
    download inteiro se perde — foi o que aconteceu com setenta e nove casos. Cada caso compactado passa a ser um
    arquivo de 700 kB que o build seguinte aproveita, e a retomada custa o que falta, não o que já foi feito.
    """
    np.savez_compressed(directory / ROW_FILE, points=row["points"], normals=row["normals"], cp=row["cp"],
                        summary=np.array(json.dumps({"params": row["params"], "forces": row["forces"],
                                                     "provenance": row["provenance"]}, ensure_ascii=False)))


def _load_row(directory: Path) -> dict[str, Any] | None:
    """O caso já compactado, quando ele está ao lado do cru."""
    path = directory / ROW_FILE
    if not path.is_file():
        return None
    stored = np.load(path, allow_pickle=True)
    summary = json.loads(str(stored["summary"]))
    return {"points": stored["points"], "normals": stored["normals"], "cp": stored["cp"],
            "params": summary["params"], "forces": summary["forces"], "provenance": summary["provenance"]}


def build(root: Path | None = None, *, samples: int | None = None, n_points: int = 2048,
          scratch: Path | None = None, force: bool = False) -> Path:
    """Baixa e compacta ``samples`` casos, um de cada vez, e devolve o caminho do ``.npz``.

    Um de cada vez porque o cru é grande: o ``.vtp`` do CRM pesa 231 MB e o compactado 50 kB. Baixar dezoito gigabytes
    para depois converter deixaria o disco sem espaço no meio do caminho; baixar, converter e descartar cabe em 300 MB.
    """
    import requests

    root = root or dataset_root()
    scratch = scratch or root / "_raw"
    destination = compact_path(root)
    if destination.is_file() and not force:
        print(f"{destination} já existe ({destination.stat().st_size / 1e6:.1f} MB); use --force para refazer")
        return destination

    headers = {"Authorization": f"Bearer {_token()}"}
    api = requests.get(f"https://huggingface.co/api/datasets/luminary-shift/{REPO}/tree/main?recursive=true",
                       headers=headers, timeout=120).json()
    cases = _case_ids(api)
    if samples is not None:
        cases = cases[:samples]
    print(f"{len(cases)} casos em luminary-shift/{REPO}, {n_points} pontos por caso")

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    base = f"https://huggingface.co/datasets/luminary-shift/{REPO}/resolve/main/{CASE_DIR}"

    for index, case in enumerate(cases, 1):
        directory = scratch / case
        surface_file = directory / SURFACE

        def fetch(case: str = case, directory: Path = directory, surface_file: Path = surface_file) -> int:
            """Baixa a superfície e os sidecars deste caso; devolve o tamanho do ``.vtp``.

            Os argumentos têm valor padrão de propósito: sem eles a função fecharia sobre a variável do laço, e a
            iteração seguinte mudaria o que ela baixa (``B023``).
            """
            size = _download(f"{base}/{case}/{SURFACE}", surface_file, headers)
            for sidecar in SIDECARS:
                _download(f"{base}/{case}/{sidecar}", directory / sidecar, headers)
            return size

        done_row = _load_row(directory)
        if done_row is not None and not force:
            rows.append(done_row)
            print(f"  [{index}/{len(cases)}] {case}: compactado de uma rodada anterior")
            continue
        if not surface_file.is_file():
            started = time.time()
            size = fetch()
            print(f"  [{index}/{len(cases)}] {case}: {size / 1e6:.0f} MB em {time.time() - started:.0f} s")
        elif index % 10 == 0:
            print(f"  [{index}/{len(cases)}] {case}: já estava em disco")
        try:
            compacted = compact_case(directory, n_points, seed=index)
        except Exception as exc:                        # noqa: BLE001 - um arquivo cortado é um download que falhou
            # o caso 9 desta campanha ficou cortado por um kill no meio do download: o arquivo existia e não era o
            # arquivo. Um arquivo em disco que não abre não é cache, é lixo — apaga e baixa de novo, uma vez.
            print(f"  [{index}/{len(cases)}] {case}: {type(exc).__name__} ao ler o caso; baixando de novo")
            for stale in [surface_file, *(directory / sidecar for sidecar in SIDECARS)]:
                stale.unlink(missing_ok=True)
            started = time.time()
            try:
                fetch()
                compacted = compact_case(directory, n_points, seed=index)
                print(f"  [{index}/{len(cases)}] {case}: refeito em {time.time() - started:.0f} s")
            except Exception as again:                  # noqa: BLE001 - um caso que não abre duas vezes é do dado
                # o caso 82 tem 236 MB, cabeçalho válido e 1,59 milhão de pontos — e o leitor devolve zero. Não é
                # rede, é o arquivo deles. Um caso entre oitenta e dois não derruba a régua: ele sai do corpus com o
                # motivo escrito, que é o que o cartão publica.
                reason = f"{type(again).__name__}: {again}"
                print(f"  [{index}/{len(cases)}] {case}: FORA do corpus — {reason}")
                skipped.append({"case": case, "reason": reason})
                for stale in [surface_file, *(directory / sidecar for sidecar in SIDECARS)]:
                    stale.unlink(missing_ok=True)
                continue
        row = {"case": case, **compacted}
        _save_row(directory, {key: value for key, value in row.items() if key != "case"})
        rows.append(row)
        surface_file.unlink()                            # o cru não fica: o compactado já o contém
        for sidecar in SIDECARS:
            (directory / sidecar).unlink(missing_ok=True)

    if skipped:
        print(f"{len(skipped)} caso(s) fora do corpus: {', '.join(s['case'] for s in skipped)}")
    _write(destination, rows, skipped)
    return destination


def _write(path: Path, rows: list[dict[str, Any]], skipped: list[dict[str, str]] | None = None) -> None:
    """Grava o experimento num ``.npz``: arrays empilhados + um JSON com parâmetros, forças e procedência.

    Os casos que ficaram de fora vão junto, com o motivo: um corpus que esconde o que não entrou é um corpus
    que mente sobre a cobertura dele.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    param_names = sorted({k for row in rows for k in row["params"]})
    force_names = sorted({k for row in rows for k in row["forces"]})
    np.savez_compressed(
        path,
        points=np.stack([r["points"] for r in rows]),
        normals=np.stack([r["normals"] for r in rows]),
        cp=np.stack([r["cp"] for r in rows]),
        case_ids=np.array([r["provenance"]["case"] for r in rows]),
        params=np.array([[r["params"].get(k, np.nan) for k in param_names] for r in rows], dtype=np.float64),
        forces=np.array([[r["forces"].get(k, np.nan) for k in force_names] for r in rows], dtype=np.float64),
        param_names=np.array(param_names),
        force_names=np.array(force_names),
        provenance=np.array(json.dumps({"dataset": REPO, "licence": "cc-by-nc-4.0",
                                        "usage": "validation-only", "cases": [r["provenance"] for r in rows],
                                        "skipped": skipped or []}, ensure_ascii=False)),
    )
    print(f"{path}: {len(rows)} casos, {path.stat().st_size / 1e6:.1f} MB")


# -------------------------------------------------------------------------------------------------- semear e dividir
def split(n_cases: int, *, every: int = 6) -> dict[str, list[int]]:
    """A divisão por geometria: um em cada seis casos é held-out, o seguinte é validação, o resto treina.

    A Luminary não publica divisão para o ``-sample``: esta é nossa, e o relatório diz isso. Ela é sistemática (e não
    sorteada) para que a mesma semente não seja a diferença entre dois números, e é **por caso**, nunca por ponto: os
    oitenta e dois variantes são oitenta e dois corpos.
    """
    test = list(range(0, n_cases, every))
    validation = list(range(1, n_cases, every))
    train = [i for i in range(n_cases) if i not in set(test) | set(validation)]
    return {"train": train, "validation": validation, "test": test}


def load(root: Path | None = None) -> dict[str, Any]:
    """O experimento compactado, com os nomes resolvidos."""
    path = compact_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: rode `python -m benchmarks.lpm_shift_wing build` primeiro "
                                f"(ou aponte {DATA_ENV} para o diretório dele)")
    data = np.load(path, allow_pickle=False)
    payload = {k: data[k] for k in data.files}
    payload["param_names"] = [str(s) for s in payload["param_names"]]
    payload["force_names"] = [str(s) for s in payload["force_names"]]
    payload["case_ids"] = [str(s) for s in payload["case_ids"]]
    payload["provenance"] = json.loads(str(payload["provenance"]))
    payload["path"] = str(path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "info"), nargs="?", default="info")
    parser.add_argument("--out", type=Path, default=None, help=f"diretório do experimento (padrão {DEFAULT_ROOT})")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.action == "build":
        build(args.out, samples=args.samples, n_points=args.points, force=args.force)
        return 0

    data = load(args.out)
    n = len(data["case_ids"])
    parts = split(n)
    print(f"{data['path']}: {n} casos x {data['cp'].shape[1]} pontos")
    print(f"  treino {len(parts['train'])}, validação {len(parts['validation'])}, held-out {len(parts['test'])}")
    print(f"  Cp: {data['cp'].min():.3f} .. {data['cp'].max():.3f}")
    importances = {k: (float(np.nanmin(data["params"][:, i])), float(np.nanmax(data["params"][:, i])))
                   for i, k in enumerate(data["param_names"])}
    for key in ("mach", "alpha", "AR", "Lambda_c_4", "b", "reynolds_number"):
        if key in importances:
            lo, hi = importances[key]
            print(f"  {key:16s} {lo:10.3f} .. {hi:10.3f}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
