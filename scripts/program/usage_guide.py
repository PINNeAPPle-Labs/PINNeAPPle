#!/usr/bin/env python3
"""Build the usage guide PDF from ``docs/program/usage/``.

The templates are the source: one markdown file per phase, each with code that
``scripts/program/usage_check.py`` actually runs. This script renders them into one document — a cover, an index of
the 44 use cases, and one section per phase with the code and where it lives — so the guide cannot drift from the
templates, and the templates cannot drift from the code without the checker failing.

    python scripts/program/usage_guide.py --out /tmp/pinneapple-usage.pdf [--publish <site checkout>]
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                # the report builder lives in the repository, not in site-packages
    sys.path.insert(0, str(ROOT))
USAGE = ROOT / "docs" / "program" / "usage"

TITLE = re.compile(r"^#\s+(\d+)\s+—\s+(.+)$", re.M)
BLOCK = re.compile(r"```python\n(.*?)```", re.S)
REQUIRES = re.compile(r"<!--\s*requires:\s*([^>]+?)\s*-->")
EXPECT = re.compile(r"\*\*What to expect\.\*\*\s*(.+?)(?=\n\n|\n#)", re.S)
LIVES = re.compile(r"## Where it lives\n(.*?)(?=\n## |\Z)", re.S)

#: One line in Portuguese per phase, for the guide's index and its section headings. The templates are written in
#: English because the code is; the guide is read by people, and this is the language of the ones it is written for.
SUMMARY = {
    "01": "o estado do programa como arquivo verificado, não como memória",
    "02": "o domínio, os sistemas de coordenadas e a interface entre subdomínios, num só lugar",
    "03": "geometria CAD com verificação de desenho: contornos fechados, dimensões e ida-e-volta de STEP",
    "04": "malha: o container e o gmsh atrás do mesmo nome, com qualidade e conversão entre formatos",
    "05": "a especificação do problema, recusada antes de rodar quando se contradiz ou está subdeterminada",
    "06": "um contrato de resultado para solver clássico, neural e externo, com cancelamento e checkpoint",
    "07": "OpenFOAM, FEniCSx e CalculiX de ponta a ponta, e BLOCKED quando o backend não existe",
    "08": "álgebra linear e famílias numéricas: LU, QR, Cholesky, CG, GMRES, BiCGSTAB, e o que cada uma exige",
    "09": "escolha automática de solver a partir da especificação e do que esta máquina realmente tem",
    "10": "o dataset físico como um schema, com os sete portões e os formatos que esta instalação lê",
    "11": "a fábrica paramétrica: DOE até solver até dataset de estudo, com orçamento medido",
    "12": "uma porta para 107 arquiteturas: build, train, predict, evaluate, save, load, export",
    "13": "o registro de capacidades: o que cada arquitetura aceita, medido e não declarado",
    "14": "comparação de arquiteturas com sementes e portões de verificação",
    "15": "busca automática de arquitetura e hiperparâmetros dentro de um orçamento declarado",
    "16": "a fábrica de perdas: termos de PDE, contorno, energia, simetria, e o balanceador",
    "17": "separação de dados sem vazamento: por parâmetro, por tempo, por fidelidade, e domínio de operação",
    "18": "VeriPhysics: verificação numérica, validação de modelo e aceitação de aplicação, estágio por estágio",
    "19": "adaptador universal para modelo externo, com a interface que ele tem de cumprir",
    "20": "quantificação de incerteza: ensembles, MC dropout, conformal",
    "21": "calibração e propagação da incerteza até a grandeza que o cliente lê",
    "22": "inversão de parâmetros e campos atrás de uma API só",
    "23": "escolha automática do método inverso, com o motivo de cada candidato",
    "24": "projeto inverso e otimização sobre o surrogate",
    "25": "gêmeo digital: o estado, a previsão e a assimilação num objeto",
    "26": "assimilação de dados e sensores, incluindo sensor que chega fora de ordem",
    "27": "gêmeos hierárquicos e multifísica",
    "28": "visualização: campo, comparação de soluções e o que esta instalação consegue renderizar",
    "29": "Blender e Three.js a partir da mesma cena",
    "30": "relatório automático com evidência: cada número rastreável à fonte",
    "31": "registro de modelos e API de inferência",
    "32": "o PINNeAPPle Studio consumindo a biblioteca sem reimplementar nada",
    "33": "acoplamento multifísica: portas, componentes e o sistema que os fecha",
    "34": "motor de conhecimento de engenharia: o que a biblioteca sabe sobre o caso",
    "35": "exploração do espaço de projeto",
    "36": "aprendizado ativo e multifidelidade",
    "37": "orquestração de fluxo de trabalho",
    "38": "computação distribuída: alvo local, shell e ssh, com a disponibilidade medida antes de usar",
    "39": "aprendizado contínuo e ciclo de vida do modelo",
    "40": "serviço: schema de entrada, recusa de unidade errada e as quatro respostas de uma fronteira",
    "41": "registro de ativos de engenharia",
    "42": "biblioteca de componentes de engenharia (tubo, trocador, perfil de pressão)",
    "43": "validação experimental e metrologia",
    "44": "descoberta científica: EDL, SINDy, PDE-FIND e o teste dimensional",
}


def parse(path: Path) -> dict:
    """One template file, as the pieces the guide needs."""
    text = path.read_text()
    header = TITLE.search(text)
    if not header:
        raise SystemExit(f"{path.name} has no '# NN — Title' heading; the guide cannot index it")
    body = text[header.end():]
    purpose = _paragraph(body)
    blocks = []
    for match in BLOCK.finditer(text):
        needs = REQUIRES.findall(text[: match.start()])
        blocks.append({"code": match.group(1).rstrip(), "needs": needs[-1] if needs else ""})
    expect = EXPECT.search(text)
    lives = LIVES.search(text)
    return {
        "id": header.group(1),
        "title": header.group(2).strip(),
        "summary": SUMMARY.get(header.group(1), ""),
        "purpose": purpose,
        "blocks": blocks,
        "expect": re.sub(r"\s+", " ", expect.group(1)).strip() if expect else "",
        "lives": _bullets(lives.group(1) if lives else ""),
        "file": path.name,
    }


def markdown_to_markup(text: str) -> str:
    """Markdown inline formatting as the report builder's markup, with the characters reportlab reserves escaped.

    The templates are markdown because they are read on a screen; the PDF is not, and a literal ``**`` in a technical
    guide is the markdown leaking through. Escaping comes first, so a bolded ``a < b`` stays a comparison.
    """
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.S)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="8">\1</font>', text, flags=re.S)
    # a template that quoted a long output with a double-backtick fence leaves one backtick on each side; the PDF has
    # no markdown to honour, and a stray backtick reads as a typo
    return text.replace("`", "")


def wrap_code(code: str, width: int = 92) -> str:
    """Break code lines that would overflow the page, keeping the continuation distinguishable."""
    lines = []
    for line in code.splitlines():
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > width // 2 else width
            lines.append(line[:cut].rstrip())
            line = "    " + line[cut:].lstrip()
        lines.append(line)
    return "\n".join(lines)


def _bullets(section: str) -> list[str]:
    """The bullet list of a section, with a wrapped bullet joined back into one line."""
    items: list[str] = []
    for line in section.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("- "):
            items.append(line.lstrip()[2:].strip())
        elif items:
            items[-1] = f"{items[-1]} {line.strip()}"
    return items


def _paragraph(body: str) -> str:
    """The first prose paragraph of the file, with its line breaks joined."""
    for chunk in body.split("\n\n"):
        stripped = chunk.strip()
        if stripped and not stripped.startswith(("#", "```", "<!--", "**What")):
            return re.sub(r"\s+", " ", stripped)
    return ""


def write_index(phases: list[dict]) -> Path:
    """``docs/program/usage/README.md``, from the files themselves, so the index cannot go stale."""
    lines = [
        "# Usage templates, one per phase",
        "",
        "One file per phase of the 44-phase program: what it gives you, the code that uses it, what to expect, and",
        "where it lives. Every Python block is **executed** by `scripts/program/usage_check.py`; a block that needs",
        "software this repository does not ship says so above itself with `<!-- requires: … -->`.",
        "",
        "```bash",
        "python scripts/program/usage_check.py            # run every template",
        "python scripts/program/usage_check.py --list     # what each one needs",
        "python scripts/program/usage_guide.py --out guia.pdf   # the whole set as one document",
        "```",
        "",
        "| Phase | Use case | What it answers |",
        "| --- | --- | --- |",
    ]
    for phase in phases:
        lines.append(f"| [{phase['id']}]({phase['file']}) | {phase['title']} | {phase['summary']} |")
    lines.append("")
    target = USAGE / "README.md"
    target.write_text("\n".join(lines))
    return target


def render(phases: list[dict], out: Path) -> Path:
    from pinneapple_tools.reporting.paperkit import Paper

    paper = Paper(
        title="PINNeAPPle — guia de uso por caso de uso",
        subtitle="44 templates executáveis, um por fase do programa",
        report_id="PINNEAPPLE-USAGE",
        footer="PINNeAPPle Labs · guia de uso · código em docs/program/usage/",
    )
    executable = sum(1 for phase in phases for block in phase["blocks"] if not block["needs"])
    declared = sum(1 for phase in phases for block in phase["blocks"] if block["needs"])
    paper.abstract(
        f"Quarenta e quatro casos de uso, um template por caso, cada um <b>executado</b> antes de entrar aqui. "
        f"{executable} blocos rodam nesta máquina; {declared} declaram o software que precisam e aparecem como tal, "
        "em vez de fingir uma execução. O template é a fonte: <b>docs/program/usage/</b>, e "
        "<b>scripts/program/usage_check.py</b> roda todos e falha quando o código anda e a documentação não."
    )

    paper.section("Como usar este guia")
    paper.p(
        "Cada seção é um caso de uso: o que a fase entrega, o código que a usa, o resultado que se deve ver e onde "
        "o código vive no repositório. Copie o bloco, rode do diretório raiz do repositório. Se o bloco declara "
        "software — OpenFOAM, FEniCSx, CalculiX, Blender, GPU — ele está marcado, e o texto diz o que instalar.",
    )
    paper.p(
        "O guia não é um resumo do que existe: é o que foi <b>medido</b>. Quando uma fase tem um limite, o limite "
        "aparece no texto em vez de desaparecer — um wrapper bloqueado por dependência, um export que o traçador não "
        "consegue ver, um método que só vale sob a hipótese que ele mesmo declara.",
    )
    paper.table(
        [["Fase", "Caso de uso", "O que resolve"]]
        + [[phase["id"], phase["title"], markdown_to_markup(phase["summary"])] for phase in phases],
        caption=f"Os {len(phases)} casos de uso",
        col_widths_cm=[1.1, 5.2, 9.7],
    )

    for phase in phases:
        paper.pagebreak()
        paper.section(f"{phase['id']} · {phase['title']}")
        if phase["summary"]:
            paper.p(f"<b>Para quê:</b> {phase['summary']}.")
        paper.p(markdown_to_markup(phase["purpose"]))
        for index, block in enumerate(phase["blocks"]):
            if index:
                # two code blocks in a row read as one; the rule keeps "the first example" and "the second" apart
                paper.p("<font size=7 color='#8a8a8a'>· · ·</font>")
            if block["needs"]:
                paper.p(f"<i>Precisa de: {block['needs']} — não roda nesta máquina, e por isso não é medido aqui.</i>")
            paper.code(wrap_code(block["code"]))
        if phase["expect"]:
            paper.p(f"<b>O que esperar:</b> {markdown_to_markup(phase['expect'])}")
        if phase["lives"]:
            paper.bullets([markdown_to_markup(line) for line in phase["lives"]])

    paper.section("Reproduzir")
    paper.p("Os mesmos templates, rodados como um portão:")
    paper.code("python scripts/program/usage_check.py            # todos\n"
               "python scripts/program/usage_check.py --only 12 40  # um por um\n"
               "python scripts/program/usage_guide.py --out guia.pdf  # refaz este PDF")
    paper.p(
        "O estado do programa do qual estas fases vêm está em <b>docs/program/status.json</b>, verificado por "
        "<b>scripts/program_status.py --check</b> e publicado em <b>programa/status.pdf</b>.",
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    paper.build(str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--publish", type=Path, default=None, help="site checkout to copy the PDF into")
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--index", action="store_true", help="rewrite docs/program/usage/README.md and exit")
    arguments = parser.parse_args(argv)

    files = sorted(path for path in USAGE.glob("*.md") if TITLE.search(path.read_text()))
    if arguments.only:
        wanted = set(arguments.only)
        files = [path for path in files if TITLE.search(path.read_text()).group(1) in wanted]
    if not files:
        print("no usage templates found in docs/program/usage/")
        return 1

    phases = [parse(path) for path in files]
    if arguments.index:
        print(f"wrote {write_index(phases)} — {len(phases)} use cases")
        return 0
    target = render(phases, arguments.out)
    print(f"wrote {target} — {len(phases)} use cases, {sum(len(p['blocks']) for p in phases)} code blocks")
    if arguments.publish:
        destination = arguments.publish / "programa" / "guia-de-uso.pdf"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, destination)
        print(f"published {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
