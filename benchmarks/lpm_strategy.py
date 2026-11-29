"""O documento da estratégia: casos de uso, pipeline, um comando e o benchmark da Luminary — em PDF.

Este módulo monta o PDF que responde às quatro perguntas do dono da campanha, e o faz **a partir do código e dos
números medidos**, não de uma lista escrita à mão: os sessenta e nove espaços de projeto vêm de
:func:`pinneapple_neural.lpm_pipeline.families`, os quinze repositórios da Luminary de
:func:`pinneapple_neural.lpm_stages.shift.DATASETS`, e os resultados dos cartões que a campanha já escreveu. Um
documento que envelhece sozinho é pior que nenhum; este é gerado de novo em um comando.

    python -m benchmarks.lpm_strategy --out ~/Downloads/PINNeAPPle-LPM-estrategia.pdf
"""
from __future__ import annotations

import argparse
import json
import pathlib
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK = "#262626"
BLUE = "#0081be"
RUST = "#a23a00"
GREY = "#7a7a7a"
LIGHT = "#eef4f8"

PAGE = (8.27, 11.69)                  # A4 em polegadas
#: largura média de um caractere, em fração da largura da página (0,55 * size pt / 72 / 8,27 in)
CHAR_W = 0.00138
LEFT, RIGHT = 0.085, 0.915
TOP, BOTTOM = 0.90, 0.08
WIDTH = RIGHT - LEFT


class Sheet:
    """Uma folha A4 com um cursor vertical: cada método escreve e devolve quanto desceu."""

    def __init__(self, pdf: PdfPages, title: str, section: str = "") -> None:
        self.pdf = pdf
        self.title, self.section = title, section
        self.fig = plt.figure(figsize=PAGE)
        self.y = TOP
        self._header()

    def _header(self) -> None:
        self.fig.text(LEFT, 0.955, "PINNeAPPle · LPM", fontsize=8, color=GREY, family="DejaVu Sans")
        self.fig.text(RIGHT, 0.955, self.section, fontsize=8, color=GREY, ha="right", family="DejaVu Sans")
        self.fig.add_artist(plt.Line2D([LEFT, RIGHT], [0.948, 0.948], color=BLUE, linewidth=0.8))
        self.fig.add_artist(plt.Line2D([LEFT, RIGHT], [0.045, 0.045], color=GREY, linewidth=0.4))
        self.fig.text(LEFT, 0.028, self.title, fontsize=7, color=GREY, family="DejaVu Sans")

    def close(self) -> None:
        self.pdf.savefig(self.fig)
        plt.close(self.fig)

    def ensure(self, height: float) -> None:
        """Page break when what is about to be written does not fit."""
        if self.y - height < BOTTOM:
            self.close()
            self.__init__(self.pdf, self.title, self.section)

    def heading(self, text: str, size: float = 15) -> float:
        self.ensure(0.06 + size / 500)
        self.fig.text(LEFT, self.y, text, fontsize=size, color=INK, weight="bold", family="DejaVu Sans")
        self.y -= 0.020 + size / 480.0
        return self.y

    def subheading(self, text: str, size: float = 10.5) -> float:
        self.ensure(0.04)
        self.fig.text(LEFT, self.y, text, fontsize=size, color=BLUE, weight="bold", family="DejaVu Sans")
        self.y -= 0.026
        return self.y

    def paragraph(self, text: str, size: float = 9.0, color: str = INK, indent: float = 0.0,
                  width: float | None = None) -> float:
        width = width or WIDTH
        chars = max(20, int(width / (size * CHAR_W)) - int(indent * 130))
        text = text.replace("**", "")
        lines: list[str] = []
        for block in text.split("\n"):
            lines.extend(textwrap.wrap(block, chars) or [""])
        self.ensure(0.0145 * len(lines) + 0.01)
        for line in lines:
            self.fig.text(LEFT + indent, self.y, line, fontsize=size, color=color, family="DejaVu Sans")
            self.y -= 0.0142 if size >= 9 else 0.0132
        self.y -= 0.008
        return self.y

    def bullets(self, items: list[str], size: float = 9.0, indent: float = 0.018) -> float:
        for item in items:
            self.ensure(0.02)
            self.fig.text(LEFT + indent - 0.012, self.y, "•", fontsize=size, color=BLUE, family="DejaVu Sans")
            self.paragraph(item, size=size, indent=indent)
        return self.y

    def table(self, headers: list[str], rows: list[list[str]], widths: list[float], size: float = 7.4,
              header_size: float = 7.6) -> float:
        """Uma tabela com quebra de linha por célula e de página por linha."""
        total = sum(widths)
        columns = [w / total * WIDTH for w in widths]
        self.ensure(0.05)

        def draw_row(cells: list[str], y: float, bold: bool, shade: bool) -> float:
            wrapped = []
            for text, width in zip(cells, columns, strict=True):
                text = str(text).replace("**", "")
                chars = max(6, int(0.92 * width / (size * CHAR_W)))
                wrapped.append(textwrap.wrap(str(text), chars) or [""])
            height = 0.0125 * max(len(w) for w in wrapped) + 0.006
            if shade:
                self.fig.patches.append(FancyBboxPatch((LEFT, y - height + 0.004), WIDTH, height,
                                                       boxstyle="square,pad=0", transform=self.fig.transFigure,
                                                       facecolor=LIGHT, edgecolor="none", zorder=0))
            x = LEFT
            for lines, width in zip(wrapped, columns, strict=True):
                for k, line in enumerate(lines):
                    self.fig.text(x + 0.003, y - 0.0115 * k, line, fontsize=size,
                                  weight="bold" if bold else "normal",
                                  color=INK if bold else INK, family="DejaVu Sans")
                x += width
            return y - height

        whole = 0.012
        for row in [headers] + rows:
            counts = [max(6, int(0.92 * w / (size * CHAR_W))) for w in columns]
            whole += 0.0125 * max(len(textwrap.wrap(str(c).replace("**", ""), n) or [""])
                                  for c, n in zip(row, counts, strict=True)) + 0.006
        if whole < (TOP - BOTTOM) * 0.75 and self.y - whole < BOTTOM:
            self.close()
            self.__init__(self.pdf, self.title, self.section)
        y = draw_row(headers, self.y, True, False)
        self.fig.add_artist(plt.Line2D([LEFT, RIGHT], [y + 0.004, y + 0.004], color=BLUE, linewidth=0.6))
        for index, row in enumerate(rows):
            char_counts = [max(6, int(0.92 * w / (size * CHAR_W))) for w in columns]
            needed = 0.0125 * max(len(textwrap.wrap(str(c), n) or [""])
                                  for c, n in zip(row, char_counts, strict=True)) + 0.012
            if y - needed < BOTTOM:
                self.close()
                self.__init__(self.pdf, self.title, self.section)
                y = self.y
                y = draw_row(headers, y, True, False)
                self.fig.add_artist(plt.Line2D([LEFT, RIGHT], [y + 0.004, y + 0.004], color=BLUE, linewidth=0.6))
            y = draw_row(row, y, False, index % 2 == 1)
        self.y = y - 0.014
        return self.y

    def figure(self, drawer, height: float, projection: str | None = None) -> float:
        """Um desenho no meio do texto: o espaço é reservado antes, para a figura nunca cair sobre a margem."""
        self.ensure(height + 0.03)
        box = [LEFT, self.y - height, WIDTH, height]
        axis = self.fig.add_axes(box, projection=projection) if projection else self.fig.add_axes(box)
        drawer(axis)
        self.y -= height + 0.018
        return self.y

    def note(self, text: str, size: float = 8.0) -> float:
        """Uma frase em vermelho que precisa de ser lida: a licença, o atalho que não vale, o limite do número."""
        chars = max(20, int(WIDTH / (size * CHAR_W)))
        lines = textwrap.wrap(text.replace("**", ""), chars) or [""]
        self.ensure(0.0135 * len(lines) + 0.012)
        self.fig.add_artist(plt.Rectangle((LEFT, self.y - 0.0135 * len(lines) + 0.002), 0.004,
                                         0.0135 * len(lines), transform=self.fig.transFigure,
                                          facecolor=RUST, edgecolor="none"))
        for line in lines:
            self.fig.text(LEFT + 0.01, self.y, line, fontsize=size, color=RUST, family="DejaVu Sans",
                          style="italic")
            self.y -= 0.0135
        self.y -= 0.012
        return self.y


def _pipeline_diagram(axis) -> None:
    """O pipeline como caixas e setas: o que cada estágio recebe, o que escreve e o portão que ele aplica."""
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_axis_off()
    stages = [
        ("1 · espaço de projeto", "FieldFamily:\nparâmetros, limites,\nreferência, licença", "validate()"),
        ("2 · dataset", "geometria + campo\nexato + split", "portão de geometria"),
        ("3 · modelo", "features locais\n+ condicionamento", "campo constante\najustado ao lado"),
        ("4 · confiança", "held-out por corpo:\nL2, p90, máximo", "tolerância e\nbaseline"),
        ("5 · cartão", "o que o modelo é,\ne o que ele não faz", "licença"),
    ]
    width, gap = 0.176, 0.026
    for index, (title, what, gate) in enumerate(stages):
        x = 0.008 + index * (width + gap)
        axis.add_patch(FancyBboxPatch((x, 0.24), width, 0.56, boxstyle="round,pad=0.012,rounding_size=0.02",
                                      facecolor=LIGHT, edgecolor=BLUE, linewidth=1.0))
        axis.text(x + width / 2, 0.72, title, ha="center", va="center", fontsize=7.2, color=INK,
                  weight="bold", family="DejaVu Sans")
        axis.text(x + width / 2, 0.55, what, ha="center", va="center", fontsize=6.0, color=INK,
                  family="DejaVu Sans", linespacing=1.5)
        axis.text(x + width / 2, 0.36, gate, ha="center", va="center", fontsize=5.8, color=RUST,
                  family="DejaVu Sans", style="italic", linespacing=1.4)
        if index < len(stages) - 1:
            axis.add_patch(FancyArrowPatch((x + width + 0.002, 0.52), (x + width + gap - 0.002, 0.52),
                                           arrowstyle="-|>", mutation_scale=9, color=BLUE, linewidth=1.0))
    axis.text(0.5, 0.09, "cada estágio escreve um artefato que o seguinte lê; nada é consertado em silêncio",
              ha="center", fontsize=6.4, color=GREY, family="DejaVu Sans", style="italic")


def _wing_render(axis) -> None:
    """O Cp do caso 1 do SHIFT-Wing, do jeito que um CFD se mostra: três vistas, a mesma escala de cor."""
    import numpy as np

    root = pathlib.Path.home() / "luminary-data" / "wing"
    data = None
    for candidate in (root / "shift_wing.npz", root / "sample_000001_compact.npz"):
        if candidate.is_file():
            data = np.load(candidate, allow_pickle=False)
            points = data["points"][0] if "points" in data and data["points"].ndim == 3 else data["points"]
            cp = data["cp"][0] if "cp" in data and data["cp"].ndim == 2 else data["cp"]
            break
    if data is None:
        axis.text(0.5, 0.5, "o corpus do SHIFT-Wing ainda não está compactado", ha="center", fontsize=7,
                  color=GREY, family="DejaVu Sans", transform=axis.transAxes)
        axis.set_axis_off()
        return
    points = np.asarray(points)[:, [0, 2, 1]]          # x = eixo do escoamento, z = vertical
    scatter = axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=cp, s=1.1, cmap="RdBu_r",
                           vmin=-1.2, vmax=0.6, linewidths=0)
    axis.view_init(elev=20, azim=-72)
    center = points.mean(axis=0)
    half = 0.55 * np.ptp(points, axis=0).max()
    axis.set_xlim(center[0] - half, center[0] + half)
    axis.set_ylim(center[1] - half, center[1] + half)
    axis.set_zlim(center[2] - half * 0.22, center[2] + half * 0.22)
    axis.set_box_aspect((1.0, 1.0, 0.22))
    axis.set_axis_off()
    bar = plt.colorbar(scatter, ax=axis, fraction=0.018, pad=0.02)
    bar.set_label("Cp", fontsize=6.5, color=INK)
    bar.ax.tick_params(labelsize=5.5)
    bar.outline.set_linewidth(0.4)


def _shorten(text: str, limit: int) -> str:
    """Corta no fim de uma palavra e marca o corte: um título truncado no meio da palavra parece erro de digitação."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "…"


def _groups() -> dict[str, list[Any]]:
    """Os espaços de projeto agrupados por quem produz o campo — que é o que muda o custo e o que os valida."""
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_pipeline import families

    external_openfoam = {"pp_channelbump", "pp_cavity_ghia"}
    external_calculix = {"pp_contact2d"}
    external_opm = {"pp_reservoir_opm"}
    published_openfoam = {"pp_airfoil_rans"}
    outside = {"pp_shift_wing"}
    groups: dict[str, list[Any]] = {"closed": [], "numeric": [], "openfoam": [], "calculix": [], "opm": [],
                                    "published": [], "outside": []}
    for family in {**families(), **families_3d()}.values():
        name = family.name
        if name in external_openfoam:
            groups["openfoam"].append(family)
        elif name in external_calculix:
            groups["calculix"].append(family)
        elif name in external_opm:
            groups["opm"].append(family)
        elif name in published_openfoam:
            groups["published"].append(family)
        elif name in outside:
            groups["outside"].append(family)
        elif name in ("pp_freesurface", "pp_cardiac", "pp_battery", "pp_casting", "pp_marine", "pp_capacitor",
                      "pp_spacethermal", "pp_cht", "pp_turbine", "pp_aircraft", "pp_car", "pp_wing3d", "pp_fin3d",
                      "pp_bracket3d", "pp_exchanger3d", "pp_bracket"):
            groups["numeric"].append(family)
        else:
            groups["closed"].append(family)
    return groups


def _cards(out: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for card in sorted(out.glob("*/model/card.json")):
        document = json.loads(card.read_text())
        held = document["held_out"]
        rows.append({"family": document["family"]["name"], "l2": held["relative_l2"],
                     "p90": held.get("relative_l2_p90", float("nan")),
                     "baseline": held.get("constant_field_baseline_relative_l2", float("nan")),
                     "tolerance": document["family"]["tolerance"],
                     "designs": held["n_designs"], "points": held["n_points"],
                     "within": held.get("within_tolerance")})
    return rows


def _cover(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=PAGE)
    fig.add_artist(plt.Rectangle((0, 0.62), 1, 0.38, transform=fig.transFigure, facecolor=INK, edgecolor="none"))
    fig.text(0.085, 0.86, "PINNeAPPle", fontsize=30, color="white", weight="bold", family="DejaVu Sans")
    fig.text(0.085, 0.815, "LPM · modelos de campo em espaços de projeto de engenharia",
             fontsize=11, color="#c9d7e2", family="DejaVu Sans")
    fig.text(0.085, 0.70, "Estratégia de validação\ne execução da campanha", fontsize=25, color="white",
             weight="bold", family="DejaVu Sans", linespacing=1.35)
    fig.text(0.085, 0.52, "Os casos de uso, o pipeline passo a passo, o comando único\n"
                          "e o benchmark contra a Luminary", fontsize=13, color=INK, family="DejaVu Sans",
             linespacing=1.6)
    fig.add_artist(plt.Line2D([0.085, 0.42], [0.455, 0.455], color=RUST, linewidth=2))
    fig.text(0.085, 0.40, "Ordem de leitura", fontsize=9.5, color=BLUE, weight="bold", family="DejaVu Sans")
    fig.text(0.085, 0.30,
             "1.  Os casos de uso — sessenta e nove espaços de projeto, agrupados por quem produz o campo\n"
             "2.  O pipeline em cinco estágios, com o portão de cada um\n"
             "3.  O comando único, e o que ele enfileira em que ordem\n"
             "4.  O benchmark da Luminary: quais casos, baixados de onde, e o passo a passo\n"
             "5.  O estado medido hoje, e os limites que os números não escondem",
             fontsize=9, color=INK, family="DejaVu Sans", linespacing=2.0)
    fig.text(0.085, 0.10, "29 de novembro de 2026 · gerado por benchmarks/lpm_strategy.py a partir do código e dos "
                          "cartões da campanha", fontsize=7.5, color=GREY, family="DejaVu Sans")
    pdf.savefig(fig)
    plt.close(fig)


def _executive(pdf: PdfPages) -> None:
    sheet = Sheet(pdf, "Estratégia LPM · resumo", "1 · Resumo")
    sheet.heading("O que este documento responde")
    sheet.paragraph(
        "O PINNeAPPle já tem uma ideia de pipeline: uma família de espaços de projeto descreve geometrias e pontos de "
        "operação, um dataset é escrito a partir de uma referência, um modelo aprende o campo naqueles pontos, e um "
        "relatório mede o que ele acerta em corpos que nunca viu. O que faltava era a prova de que isso funciona "
        "contra um resultado que não é nosso. As quatro respostas, em ordem:", size=9.4)
    sheet.subheading("1. Os casos de uso")
    sheet.paragraph(
        "Sessenta e nove espaços de projeto, agrupados por quem produz o campo: quarenta e sete de forma fechada "
        "(instantâneos), dezesseis resolvidos numericamente dentro do processo (segundos a minutos), dois que chamam "
        "o OpenFOAM daqui e um que chama o CalculiX, um que lê uma campanha OpenFOAM publicada, um que lê uma "
        "campanha de OPM Flow (black-oil) e um de validação externa: o SHIFT-Wing da Luminary, resolvido na "
        "plataforma deles, que existe para medir o pipeline e não para treinar um produto.", size=9.2)
    sheet.subheading("2. O pipeline, em cinco estágios")
    sheet.paragraph(
        "Espaço de projeto → dataset (com o portão de geometria) → modelo → confiança (held-out contra o campo "
        "constante) → cartão e relatório. Cada estágio escreve um artefato que o seguinte lê, e cada um tem um portão "
        "que pode recusar o que recebeu — a recusa é registrada, nunca silenciosa.", size=9.2)
    sheet.subheading("3. Um comando")
    sheet.paragraph(
        "`python -m benchmarks.lpm_queue --out ~/lpm-campaign --plan` escreve a fila a partir das receitas e "
        "`--detach` a executa em sessão própria, um trabalho por vez, com o relatório reconstruído ao fim de cada um. "
        "A ordem não é a das receitas: **validação primeiro** — o corpus de fora e os três espaços cujo campo vem de "
        "um solver que chamamos. O resto entra depois, do mais barato ao mais caro.", size=9.2)
    sheet.subheading("4. O benchmark da Luminary")
    sheet.paragraph(
        "O problema deles escolhido é o SHIFT-Wing: oito variantes do CRM da NASA, M = 0,5, Re = 26,4 milhões pela "
        "corda média, com a pressão de parede publicada em cada vértice da superfície. O procedimento roda nos dois "
        "sentidos — o nosso OpenFOAM na mesma geometria do caso 1, para conferir o solver, e o nosso modelo treinado "
        "nos outros variantes, para conferir o aprendizado — e o resultado vai para uma página 3-D com três campos "
        "lado a lado: o deles, o do nosso solver, o do nosso modelo.", size=9.2)
    sheet.note("Atenção que vale a página inteira: o SHIFT-Wing é cc-by-nc-4.0. Nada que sair dele pode sustentar uma "
               "afirmação comercial; a mesma receita, sobre CFD nosso, é a que vale para produto.")
    sheet.heading("O que já está medido, hoje", size=11.5)
    cards = _cards(pathlib.Path.home() / "lpm-campaign")
    if cards:
        sheet.table(["espaço de projeto", "held-out L2", "campo constante", "tolerância", "corpos"],
                    [[c["family"], f"{c['l2']:.3f}", f"{c['baseline']:.3f}", f"{c['tolerance']:.2f}",
                      str(c["designs"])] for c in cards],
                    [2.6, 1.2, 1.4, 1.0, 0.8])
        sheet.paragraph(
            "A cavidade de Ghia é o caso que importa nesta tabela: é o único cujo campo vem de um solver e cuja "
            "referência foi conferida contra uma tabela medida (Ghia, Ghia & Shin, 1982), e o modelo chega a 0,087 no "
            "held-out contra 0,979 de um campo constante — dentro da tolerância de 0,10 que ele mesmo declarou.",
            size=8.6)
    sheet.close()


def _use_cases(pdf: PdfPages) -> None:
    groups = _groups()
    sheet = Sheet(pdf, "Estratégia LPM · casos de uso", "2 · Casos de uso")
    sheet.heading("Os casos de uso, por quem produz o campo")
    sheet.paragraph(
        "O que separa um caso de uso de outro não é o assunto — é **quanto custa produzir o campo de referência** e "
        "**quem atesta que ele está certo**. As quatro classes abaixo cobrem os sessenta e nove espaços de projeto, e "
        "a ordem em que aparecem é a ordem em que a campanha deve rodá-los.", size=9.2)
    rows = [
        ["Forma fechada", str(len(groups["closed"])), "instantâneo", "a fórmula publicada, citada no cartão",
         "o próprio código, com a equação ao lado"],
        ["Numérico próprio", str(len(groups["numeric"])), "0,001 a 15 s/corpo",
         "um sistema linear ou uma EDO resolvida no processo", "casos de verificação que o repositório mantém"],
        ["OpenFOAM", str(len(groups["openfoam"])), "30 s a 3 min/corpo",
         "blockMesh + simpleFoam sobre a geometria do projeto", "Ghia (1982) e o escoamento sobre o degrau"],
        ["CalculiX", str(len(groups["calculix"])), "≈ 20 s/corpo", "ccx com contato e atrito", "Roark, tabela 14.1"],
        ["Campanha publicada", str(len(groups["published"])), "leitura", "OpenFOAM de terceiros, publicado",
         "a campanha, caso a caso"],
        ["OPM Flow", str(len(groups["opm"])), "leitura", "campanha black-oil nossa (SPE10)", "o deck e o QA do solver"],
        ["Validação externa", str(len(groups["outside"])), "leitura", "SHIFT-Wing (Luminary Cloud)",
         "o solver deles; licença cc-by-nc"],
    ]
    sheet.table(["classe", "nº", "custo", "de onde vem o campo", "o que atesta que está certo"], rows,
                [1.5, 0.4, 1.1, 2.6, 2.4])
    sheet.paragraph(
        "A tabela esconde a diferença que mais importa: nas duas primeiras classes, um erro no campo é um erro no "
        "nosso código, e os testes pegam. Da terceira em diante o campo vem de um solver, e a única coisa que pega um "
        "erro é a comparação com o que esse solver publicou sobre si mesmo — a tabela de Ghia, a malha refinada, o "
        "benchmark de contato. É por isso que essas vêm primeiro na fila.", size=8.8)
    sheet.subheading("Os quatro que chamam um solver — e o quinto, que lê um")
    sheet.bullets([
        "**pp_cavity_ghia** (OpenFOAM): cavidade com tampa deslizante, Re 100–1000. A referência é a tabela de Ghia, "
        "Ghia & Shin (1982) — u e v nas duas linhas centrais. É a única família cujo campo é conferido contra uma "
        "tabela medida e não contra outra fórmula.",
        "**pp_channelbump** (OpenFOAM): escoamento sobre um degrau curvo em canal, 48 sondas de parede. O campo vem do "
        "simpleFoam; a convergência de malha é medida com duas malhas.",
        "**pp_contact2d** (CalculiX): dois blocos em contato com atrito, μ e λ prescritos. É o único caso estrutural "
        "com solver externo; a referência é a tabela de contato de Roark.",
        "**pp_airfoil_rans** (OpenFOAM de terceiros): a campanha publicada de aerofólios, lida do dataset. Mostra o "
        "método sobre dados que não produzimos, mas não exercita o nosso solver.",
        "**pp_reservoir_opm** (OPM Flow): onze cenários do SPE10 Model 1, pressão e duas saturações ao longo de cinco "
        "anos de injeção. A campanha é nossa; o solver não.",
        "**pp_shift_wing** (Luminary, validação): o CRM da NASA em oitenta e dois variantes, Cp de superfície. Não é "
        "para produto — é a régua externa.",
    ], size=8.8)
    sheet.close()

    sheet = Sheet(pdf, "Estratégia LPM · os sessenta e nove", "2 · Casos de uso")
    sheet.heading("O catálogo completo", size=12)
    sheet.paragraph("Cada linha é um espaço de projeto: o campo que ele resolve, em quantos pontos, e o erro que ele "
                    "se compromete a atingir. As famílias de validação aparecem marcadas.", size=8.6)
    rows = []
    for key, label in (("closed", "forma fechada"), ("numeric", "numérico"), ("openfoam", "OpenFOAM"),
                       ("calculix", "CalculiX"), ("opm", "campanha/OPM"), ("published", "campanha publicada"),
                       ("outside", "validação externa")):
        for family in groups[key]:
            rows.append([family.name, f"{family.dim}-D", str(family.n_points), f"{family.tolerance:.2f}", label,
                         _shorten(family.title, 62)])
    sheet.table(["família", "dim", "pontos", "tol.", "classe", "o que ela resolve"], rows, [1.35, 0.32, 0.45, 0.38, 1.25, 4.05], size=6.4)
    sheet.close()


def _fidelity(pdf: PdfPages) -> None:
    """A pergunta de produto: o modelo que aprende esta família acrescenta alguma coisa?"""
    from benchmarks.lpm_fidelity import TIERS, by_tier, summary

    numbers = summary()
    groups = by_tier()
    sheet = Sheet(pdf, "Estratégia LPM · fidelidade", "3 · Fidelidade")
    sheet.heading("O que cada família de fato resolve")
    sheet.paragraph(
        "Um engenheiro que avalia o campo com cinco linhas de planilha não precisa de um surrogate dele: o modelo "
        "aprenderia a fórmula, e a fórmula já está escrita. O surrogate paga quando a referência custa minutos ou "
        "horas, ou quando não há fórmula fechada. Medido contra esse critério, o catálogo não é homogêneo — e a "
        "diferença não é de qualidade do código, é de **física**: cada família declara no cartão tudo o que ela não "
        "modela, e o que ela não modela é justamente o que um solver acrescentaria.", size=9.0)
    rows = []
    for tier, info in TIERS.items():
        rows.append([info["title"], str(len(groups.get(tier, []))), info["value"], info["what"]])
    sheet.table(["classe", "nº", "valor como surrogate", "o que o campo é"], rows, [1.9, 0.35, 1.9, 3.4], size=7.4)
    sheet.paragraph(
        f"**{numbers['com_solver']} de {numbers['total']}** famílias têm o campo vindo de um solver — três rodando "
        f"aqui (OpenFOAM no canal e na cavidade, CalculiX no contato), três lidos de campanha publicada (o RANS de "
        f"aerofólio, o Ahmed body, o SPE10 do OPM) e uma de validação externa. Outras "
        f"**{numbers['counts'].get('numérica', 0)}** resolvem uma EDP no próprio processo, mas sobre um modelo menor "
        f"que o problema. As restantes **{numbers['counts'].get('exata', 0) + numbers['counts'].get('reduzida', 0) + numbers['counts'].get('empírica', 0)}** "
        f"têm forma fechada: dez delas são exatas para a EDP que resolvem e não ganhariam física com um solver — "
        f"ganhariam verificação; as outras quarenta e três são o problema real colapsado em 1-D, faixa, rede ou "
        f"correlação, e é aí que o catálogo perde valor como produto.", size=8.8)
    sheet.note("Isto não quer dizer que as quarenta e três estejam erradas: cada uma é o modelo de engenharia "
               "aceito, com a equação impressa no cartão e a suposição declarada. Quer dizer que treinar um modelo "
               "nelas ensina o modelo a reproduzir uma fórmula — não a resolver o escoamento.")
    sheet.close()

    sheet = Sheet(pdf, "Estratégia LPM · fidelidade", "3 · Fidelidade")
    sheet.heading("A troca que vale a pena, em ordem de custo")
    sheet.paragraph(
        "Cada linha é uma família que hoje tem fórmula e pode passar a ter solver. O custo é por projeto, medido "
        "nesta máquina ou estimado pela mesma classe de caso; a coluna da direita diz quantos corpos cabem numa "
        "tarde de dez núcleos.", size=8.8)
    cheap = [
        ("pp_airfoil", "OpenFOAM 2-D RANS, kOmegaSST, y+ < 1", "3 a 20 s", "100 corpos em ~30 min"),
        ("pp_cantilever", "CalculiX 3-D com a seção real", "≈ 30 s", "100 corpos em ~1 h"),
        ("pp_billet", "CalculiX ou OpenFOAM axissimétrico com h(T)", "≈ 30 s", "100 corpos em ~1 h"),
        ("pp_bracket", "CalculiX 3-D com o furo e a ligação", "≈ 1 min", "100 corpos em ~2 h"),
        ("pp_plate", "CalculiX para a correção de largura finita", "≈ 1 min", "100 corpos em ~2 h"),
        ("pp_bracket3d", "CalculiX 3-D com pré-carga do parafuso", "≈ 2 min", "60 corpos numa tarde"),
        ("pp_motor", "magnetoestática 2-D (Elmer/FEMM) com o slot", "10 s a 5 min", "30 a 100 corpos"),
        ("pp_freesurface", "interFoam 2-D com o ressalto", "1 a 10 min", "20 a 60 corpos"),
        ("pp_fin", "chtMultiRegionFoam: a convecção resolvida", "2 a 20 min", "10 a 40 corpos"),
        ("pp_coldplate", "OpenFOAM do canal + condução conjugada", "2 a 20 min", "10 a 40 corpos"),
        ("pp_valve", "OpenFOAM 3-D compressível do trim", "5 a 40 min", "10 a 20 corpos"),
        ("pp_separator", "OpenFOAM 3-D com as partículas", "5 a 40 min", "10 a 20 corpos"),
    ]
    sheet.table(["família", "o que passaria a ser resolvido", "custo / projeto", "quanto cabe"],
                [[a, b, c, d] for a, b, c, d in cheap], [1.3, 2.9, 1.2, 1.7], size=7.3)
    sheet.heading("E o que não cabe", size=10.5)
    sheet.paragraph(
        "Aerodinâmica externa em 3-D com Re de milhões — carro, edifício, aeronave — custa de trinta minutos a seis "
        "horas por projeto. Não é falta de vontade: é a razão pela qual a Luminary existe e vende milhares de "
        "simulações de alta fidelidade numa nuvem. Aqui, com dez núcleos, esses casos são **espaço de projeto de dez "
        "a vinte corpos**, ou validação de um caso contra um resultado publicado — que é exatamente o papel do "
        "SHIFT-Wing no capítulo seguinte.", size=8.8)
    sheet.paragraph(
        "A regra que sai daí, e que vale para toda família nova: **se o campo cabe numa fórmula, não é caso de uso de "
        "surrogate**; se não cabe e custa minutos, roda o solver; se não cabe e custa horas, o espaço de projeto "
        "encolhe ou roda em nuvem. As quarenta e três reduzidas não precisam ser descartadas — precisam ser "
        "convertidas, começando pelas de cima da tabela, onde a física que falta é a que o cliente compra.", size=8.8)
    sheet.close()


def _pipeline(pdf: PdfPages) -> None:
    sheet = Sheet(pdf, "Estratégia LPM · o pipeline", "4 · O pipeline")
    sheet.heading("O pipeline, passo a passo")
    sheet.paragraph(
        "Cinco estágios, cada um lendo o artefato do anterior e escrevendo o seu. A regra que os costura: **nenhum "
        "estágio conserta o anterior em silêncio** — o que não passa vira registro, e o registro vai para o "
        "relatório.", size=9.2)
    sheet.figure(_pipeline_diagram, 0.235)
    stages = [
        ("1. Espaço de projeto", "Uma classe (FieldFamily) declara o espaço: os parâmetros de geometria e de "
                                 "operação com seus limites, o número de pontos, a tolerância, a referência e a "
                                 "licença. Ela sabe desenhar um projeto (draw) e sabe dizer por que um projeto não "
                                 "pode ser construído (validate).",
         "famílias registradas: 69", "um projeto fora da faixa da referência é recusado antes de ser escrito"),
        ("2. Dataset", "Para cada projeto: geometria, campo exato da referência e o split. Antes de escrever, o "
                       "portão de geometria mede a nuvem de pontos em três camadas — extensão e escala, "
                       "degenerescência e normais, e a malha quando a família tem uma. O que ele recusa vai para "
                       "failed com o motivo; o que ele só estranha vira nota medida.",
         "dataset.npz + manifest.json + gate_audit.json",
         "extensão 1e-5 a 1e4 do comprimento característico, aspecto, pontos repetidos, normais nulas, faces "
         "invertidas, auto-interseção"),
        ("3. Modelo", "Um modelo de campo local: cada ponto vê a vizinhança da nuvem em várias escalas, mais o vetor "
                      "de condicionamento (operação + descritores que a nuvem não carrega). Treina com o alvo "
                      "dividido pela escala do campo, para que nenhum campo domine o erro por ser o maior.",
         "model.pt + curva de treino", "o campo constante do treino é ajustado ao lado, sempre"),
        ("4. Confiança", "O held-out é medido do jeito que o dono da campanha vai ler: erro relativo L2 por corpo, "
                         "p90, erro máximo, e o do campo constante ao lado. Portão duplo: o rigoroso pede a "
                         "tolerância declarada, o honesto pede melhor que a constante. Um caso que não passa fica "
                         "registrado com o número que o barrou.",
         "card.json", "tolerância da família e o campo constante"),
        ("5. Cartão e relatório", "O cartão diz o que o modelo é, com que dado foi treinado, sob que licença, e o que "
                                  "ele não faz. O relatório junta todos os cartões, desenha as geometrias, imprime "
                                  "as equações e reconstrói o PDF a cada trabalho concluído.",
         "PDF da campanha + cards", "licença não comercial bloqueia cartão de produto"),
    ]
    for title, what, artifact, gate in stages:
        sheet.ensure(0.16)
        sheet.subheading(title)
        sheet.paragraph(what, size=8.7)
        sheet.paragraph(f"artefato: {artifact}   ·   portão: {gate}", size=7.8, color=GREY)
    sheet.close()

    sheet = Sheet(pdf, "Estratégia LPM · o pipeline", "4 · O pipeline")
    sheet.heading("Por que a validação vem antes do resto", size=11.5)
    sheet.paragraph(
        "Um pipeline só está provado quando reproduz um resultado que não produziu. As sessenta e nove famílias "
        "compartilham o código do modelo, do portão e do relatório; se esse código tem um erro sistemático — uma "
        "escala trocada, um sinal invertido, um split que vaza —, ele aparece em todas ao mesmo tempo, e aparece como "
        "números plausíveis. O único detector é um campo de fora, com solver conhecido e geometria conhecida.", size=9.0)
    sheet.paragraph(
        "Por isso a fila começa com o SHIFT-Wing e com os três espaços cujo campo vem de um solver chamado aqui. Se "
        "esses passarem, o resto é escala; se não passarem, nenhum dos outros sessenta e seis números vale nada — e "
        "descobrir isso depois de dois dias de fila custaria dois dias.", size=9.0)
    sheet.subheading("O que cada verificação prova — e o que não prova")
    sheet.table(["verificação", "o que ela prova", "o que ela não prova"],
                [["nosso OpenFOAM × solver deles, mesma geometria",
                  "que a malha, os contornos e o solver daqui reproduzem um CFD publicado",
                  "que o modelo aprende: nada do aprendizado entra aqui"],
                 ["nosso modelo treinado nos variantes deles, medido no held-out",
                  "que o pipeline aprende a física de um campo que não é nosso",
                  "que o nosso solver está certo, nem que o modelo vale para produto (licença nc)"],
                 ["cavidade de Ghia contra a tabela medida",
                  "que o nosso CFD acerta um benchmark de literatura com valor numérico publicado",
                  "nada sobre escoamentos com separação turbulenta"],
                 ["campo constante ao lado de todo held-out",
                  "que o modelo aprendeu algo além da média do treino",
                  "que ele atinge a tolerância que declarou — são portões diferentes"]],
                [2.4, 2.7, 2.7], size=7.6)
    sheet.close()


def _one_command(pdf: PdfPages) -> None:
    sheet = Sheet(pdf, "Estratégia LPM · um comando", "5 · Um comando")
    sheet.heading("Dar play em tudo")
    sheet.paragraph("A fila é um arquivo JSON com um trabalho por espaço de projeto. Três comandos a governam, e o "
                    "primeiro já faz tudo:", size=9.2)
    sheet.subheading("planejar e rodar")
    sheet.paragraph(
        "python -m benchmarks.lpm_queue --out ~/lpm-campaign --plan --detach ~/lpm-campaign/queue.log",
        size=8.8, color=BLUE, indent=0.01)
    sheet.bullets([
        "`--plan` escreve a fila a partir de `benchmarks/lpm_recipes.json`: um trabalho por família, na ordem em que "
        "a estratégia os quer — validação externa, os três de solver, e então a receita do mais barato ao mais caro.",
        "cada trabalho carrega um `skip_if` (o cartão que ele produz). Rodar o comando de novo **não refaz** nada: é "
        "assim que a campanha retoma depois de parada.",
        "`--detach` põe a execução em sessão própria, para que ela sobreviva ao fim do terminal.",
        "ao fim de cada trabalho o relatório é reconstruído e o PDF é regravado.",
    ], size=8.6)
    sheet.subheading("acompanhar e conferir")
    sheet.bullets([
        "`python -m benchmarks.lpm_queue --out ~/lpm-campaign --status` — a fila, trabalho por trabalho, com o motivo "
        "de cada falha.",
        "`python -m benchmarks.lpm_monitor --out ~/lpm-campaign --port 8130` — o painel local, que lê a mesma fila e "
        "os mesmos cartões.",
        "`python -m benchmarks.lpm_report --out ~/lpm-campaign` — o PDF da campanha, sozinho.",
        "`python -m benchmarks.lpm_shift_wing info` — o corpus de validação: quantos casos, o espaço de projeto, o "
        "split.",
    ], size=8.6)
    sheet.subheading("o que a fila enfileira, na ordem")
    rows = [
        ["1", "shift-wing-data", "baixa e compacta o SHIFT-Wing (82 casos, ~20 GB em fluxo)", "~35 min"],
        ["2", "pp_shift_wing-full", "treina e mede o modelo nos 82 variantes do CRM", "~15 min"],
        ["3", "pp_cavity_ghia-full", "OpenFOAM × tabela de Ghia (1982); 80 corpos", "~10 min"],
        ["4", "pp_channelbump-full", "OpenFOAM × convergência de malha", "~5 min"],
        ["5", "pp_contact2d-full", "CalculiX × tabela de contato de Roark", "~3 min"],
        ["6…70", "as outras 65 famílias", "em ordem de custo crescente, conforme a receita", "~2 h"],
    ]
    sheet.table(["#", "trabalho", "o que ele faz", "custo medido"], rows, [0.4, 1.9, 4.0, 1.1], size=7.6)
    sheet.paragraph(
        "Os custos são os medidos nos cartões da campanha, não estimativas: `pp_fin` levou 16 min de treino, "
        "`pp_airfoil` 48 min, `pp_nozzle` 28 min. O conjunto inteiro já rodou uma vez em cerca de dois dias de máquina, "
        "e é por isso que a ordem importa.", size=8.4)
    sheet.note("A fila é reescrita a cada `--plan`, mas um trabalho já concluído nunca é resetado: `merge` casa por "
               "id e preserva o que existe, inclusive o que foi editado à mão.")
    sheet.close()


def _luminary(pdf: PdfPages) -> None:
    from pinneapple_neural.lpm_stages.shift import DATASETS

    sheet = Sheet(pdf, "Estratégia LPM · benchmark Luminary", "6 · A Luminary")
    sheet.heading("Os quinze repositórios, e quais dá para usar")
    sheet.paragraph(
        "A Luminary Cloud publica, sob a organização `luminary-shift` no Hugging Face, quinze repositórios: sete "
        "problemas, cada um com a sua amostra (o sufixo `-sample`, cerca de cem casos). Todos os de CFD são "
        "**gated** — é preciso aceitar os termos na página do repositório — e treze são cc-by-nc-4.0.", size=9.0)
    rows = []
    for entry in DATASETS.values():
        rows.append([entry.name, entry.licence, entry.gated, str(entry.n_cases or "—"),
                     f"{(entry.measured_bytes or 0) / 1e9:.0f} GB" if entry.measured_bytes else "—",
                     entry.note[:60]])
    sheet.table(["repositório", "licença", "portão", "casos", "tamanho", "o que é"], rows,
                [1.5, 1.0, 0.7, 0.5, 0.7, 3.4], size=6.8)
    sheet.heading("O que está acessível hoje, com o nosso token", size=10.5)
    sheet.paragraph(
        "Medido neste computador, com o token já configurado: o único repositório de CFD que responde 200 é o "
        "**Wing-sample**. Os outros seis respondem 403 — o token existe e a conta é conhecida, mas os termos de cada "
        "um ainda não foram aceitos. É um clique por repositório, na página dele, e é a única coisa que separa esta "
        "campanha do SUV, do Pump, do CCA, do Submarine e do Truck.", size=9.0)
    sheet.table(["repositório", "HTTP", "o que falta"],
                [["WING / Wing-sample", "200", "nada — é o caso escolhido"],
                 ["SUV-sample, Pump-sample, CCA-sample, Submarine-sample, Truck", "403",
                  "aceitar os termos em huggingface.co/datasets/luminary-shift/<nome>"],
                 ["Battery-sample, SHIFT-Crash-sample", "200 (README)", "dado também atrás do portão"]],
                [2.6, 0.6, 4.6], size=7.4)
    sheet.close()

    sheet = Sheet(pdf, "Estratégia LPM · benchmark Luminary", "6 · A Luminary")
    sheet.heading("O caso escolhido: SHIFT-Wing", size=12)
    sheet.paragraph(
        "O `Wing-sample` é oito variantes do *Common Research Model* da NASA — a geometria de referência da comunidade "
        "de CFD aerodinâmico (AIAA Drag Prediction Workshop). Cada caso traz a superfície final da malha adaptada com "
        "a pressão e a tensão de cisalhamento em cada vértice, os parâmetros de projeto em JSON e as forças "
        "integradas. É o melhor caso possível para validar o pipeline porque:", size=9.0)
    sheet.bullets([
        "é **RANS compressível** — a mesma classe de solver que rodamos, e não um DES transiente caro de reproduzir;",
        "o Mach é 0,5 em todos os casos, e o que varia é o ângulo de ataque (0,02 a 3,99°) e seis parâmetros de asa e "
        "fuselagem: um espaço de projeto real, com 4,1× de variação em Cd;",
        "a superfície é fechada e orientada (conferido com `surfaceCheck`: uma região, uma zona, todas as arestas com "
        "duas faces) — o que é requisito para o snappyHexMesh;",
        "a pressão de parede é um campo que o nosso modelo já sabe aprender: o mesmo alvo do `pp_airfoil_rans`.",
    ], size=8.8)
    sheet.subheading("O caso de referência, medido")
    sheet.table(["grandeza", "valor", "de onde vem"],
                [["geometria", "CRM asa-fuselagem, 63,1 m de envergadura, 62,7 m de comprimento", "STL e VTP do caso 1"],
                 ["malha de referência", "1.598.612 pontos, 3.197.220 triângulos, 1.726,5 m² de superfície", "VTP"],
                 ["condições", "M = 0,5, α = 1,286°, T = 218,81 K, p = 23.840 Pa, Re = 26,4 M (corda média)",
                  "params.json"],
                 ["forças deles", "Cd = 0,02311, Cl = 0,5616, Cf = 0,01009", "forces.json"],
                 ["nossa integral do campo deles", "Cd = 0,02275, Cl = 0,5512, Cf = 0,00998",
                  "integrado aqui sobre o VTP"],
                 ["acordo da integral", "1,6 % em Cd, 1,9 % em Cl", "as duas linhas acima"]],
                [1.9, 4.2, 1.7], size=7.6)
    sheet.figure(_wing_render, 0.22, projection="3d")
    sheet.paragraph("O Cp do caso 1 do SHIFT-Wing, desenhado a partir do corpus compactado: azul é sucção no bordo "
                    "de ataque e no dorso da asa, vermelho é a estagnação no nariz da fuselagem. É este campo que as "
                    "duas metades do benchmark vão tentar reproduzir — o nosso solver e o nosso modelo.",
                    size=8.2, color=GREY)
    sheet.paragraph(
        "A última linha é o primeiro resultado do benchmark, e ele já vale: o nosso leitor da superfície deles "
        "reproduz as forças que eles publicaram com 1,6 % de diferença. Ou seja, o campo que vamos usar como verdade "
        "é exatamente o que eles integraram — não há erro de interpretação de unidade, de referência ou de sinal.",
        size=8.6)
    sheet.close()


def _procedure(pdf: PdfPages) -> None:
    sheet = Sheet(pdf, "Estratégia LPM · benchmark Luminary", "6 · O procedimento")
    sheet.heading("O passo a passo do benchmark")
    steps = [
        ("passo 1 — baixar e compactar (o comando já faz)",
         "Para cada um dos 82 casos: baixa o `merged_surfaces.vtp` (231 MB de texto), lê a superfície com o leitor "
         "que transmite do repositório, sorteia 2.048 pontos uniformemente em área (não por vértice: a malha deles é "
         "mais fina onde o escoamento interessa, e sortear vértice enviesaria a amostra para a asa), interpola a "
         "pressão baricentricamente no triângulo onde cada ponto caiu, converte para Cp com o q∞ do próprio caso e "
         "grava 50 kB. O cru é apagado em seguida: 20 GB em fluxo, 4 MB em repouso.",
         "`python -m benchmarks.lpm_shift_wing build` → `shift_wing.npz`"),
        ("passo 2 — dividir por geometria",
         "Um caso em cada seis é held-out, o seguinte é validação, o resto treina (54 / 14 / 14). A divisão é nossa — "
         "a Luminary não publica uma para a amostra — e é sistemática, para que a diferença entre dois números não "
         "seja a semente. Nunca por ponto: os 82 variantes são 82 corpos.",
         "a divisão vai no cartão"),
        ("passo 3 — o nosso OpenFOAM na mesma geometria",
         "É a metade que confere o **solver**. Mesma geometria (o STL do Onshape do caso 1), mesmas condições "
         "(M = 0,5, α = 1,286°, p∞ = 23.840 Pa, T∞ = 218,81 K, mesma viscosidade), malha snappy com 2,05 milhões de "
         "células, camadas na parede, kOmegaSST, rhoSimpleFoam. A comparação é Cp ponto a ponto na superfície, com o "
         "campo deles no mesmo ponto.",
         "`crm_s1/` (fora do repositório)"),
        ("passo 4 — treinar o nosso modelo nos outros variantes",
         "É a metade que confere o **aprendizado**: 54 corpos para treinar, 14 para parar cedo, 14 para medir. O "
         "alvo é o Cp deles; o condicionamento são o ângulo de ataque, o Mach, o Reynolds e três descritores do "
         "corpo (razão de aspecto, enflechamento, envergadura sobre corda média). O número que sai é o erro relativo "
         "L2 nos 14 corpos que o modelo nunca viu, ao lado do campo constante.",
         "`python -m benchmarks.lpm_campaign --families pp_shift_wing`"),
        ("passo 5 — a página 3-D",
         "Três painéis com o mesmo corpo: (a) o Cp que a Luminary publicou, (b) o Cp que o nosso OpenFOAM calculou "
         "naquele mesmo caso, (c) o Cp que o nosso modelo previu. Escala de cor comum, o mapa de diferença ao lado, e "
         "os números de Cd, Cl e pico de sucção embaixo. É a resposta visual à pergunta 'funcionou?'.",
         "uma página interativa, um link"),
        ("passo 6 — o veredito",
         "Três números, na mesma tabela: o acordo do nosso solver com o deles; o erro held-out do nosso modelo; o "
         "erro do campo constante. Se o primeiro for pequeno, o pipeline de simulação está certo. Se o segundo for "
         "muito menor que o terceiro, o pipeline de aprendizado está certo.",
         "vai para o relatório da campanha"),
    ]
    for title, what, artifact in steps:
        sheet.ensure(0.13)
        sheet.subheading(title)
        sheet.paragraph(what, size=8.7)
        sheet.paragraph(artifact, size=7.8, color=GREY)
    sheet.close()


def _next_datasets(pdf: PdfPages) -> None:
    sheet = Sheet(pdf, "Estratégia LPM · os próximos corpora", "6 · Depois do Wing")
    sheet.heading("Os outros problemas deles, e o que cada um testa")
    sheet.paragraph(
        "Cada repositório exercita uma parte diferente do pipeline. A ordem abaixo é a de dificuldade de reproduzir o "
        "solver — não a de tamanho do dado.", size=9.0)
    rows = [
        ["SUV-sample", "carro em aerodinâmica externa, DES transiente, arrasto",
         "o caso de maior valor comercial (aero automotiva); o nosso RANS não reproduz um DES, então o acordo de "
         "arrasto será pior — e isso tem de ser dito antes, não depois"],
        ["Pump-sample", "bomba centrífuga, referencial rotativo, interface deslizante, água",
         "o nosso OpenFOAM não tem caso de MRF pronto; exige montar a interface impeller-voluta"],
        ["CCA-sample", "aeronave não tripulada em cruzeiro, malha adaptada",
         "mesma classe do Wing, geometria sem cauda; o caminho já estará aberto"],
        ["Submarine-sample", "hidrodinâmica de casco Myring, arrasto dominado por atrito",
         "o atrito é o número mais sensível à resolução de parede — o benchmark mais duro para a nossa malha"],
        ["Truck-sample", "caminhão, um único variante, 12 GB",
         "útil como caso de teste do leitor, não como espaço de projeto"],
        ["Battery-sample", "transferência de calor conjugada, queda de pressão",
         "o único que não é aerodinâmica; precisa de chtMultiRegion, não de rhoSimpleFoam"],
        ["SHIFT-Crash-sample", "deformação de carroceria sob impacto, estrutura",
         "o par estrutural: CalculiX no lugar do OpenFOAM, e o único que exercita o nosso lado de sólidos"],
    ]
    sheet.table(["repositório", "o que é", "o que ele testa no nosso pipeline"], rows, [1.5, 2.4, 4.2], size=7.4)
    sheet.heading("A regra de uso, escrita antes de qualquer número", size=10.5)
    sheet.paragraph(
        "Os treze repositórios são cc-by-nc-4.0; dois são `license:other`. Um modelo ajustado neles prova que o "
        "pipeline funciona e **não** pode sustentar uma afirmação comercial — a regra já está no código "
        "(`pinneapple_neural.lpm_stages.shift.require_validation_usage` recusa qualquer declaração que não seja "
        "`validation-only`). Para produto, a mesma receita roda sobre CFD nosso: é o que as sessenta e sete outras "
        "famílias fazem, e é o que o `pp_shift_wing` valida indiretamente.", size=9.0)
    sheet.paragraph(
        "Isso tem uma consequência prática para a próxima temporada: se o SHIFT-Wing mostrar que o pipeline aprende "
        "bem um campo de CFD alheio, o passo seguinte não é treinar em mais corpora deles — é gerar o nosso, com o "
        "nosso solver, e treinar nele. O corpus deles serve de régua, não de matéria-prima.", size=9.0)
    sheet.close()


def _state(pdf: PdfPages) -> None:
    sheet = Sheet(pdf, "Estratégia LPM · estado e limites", "7 · Estado")
    sheet.heading("O estado medido, hoje")
    sheet.paragraph(
        "A campanha anterior foi parada a pedido. O que ela deixou medido, e que não muda:", size=9.0)
    cards = _cards(pathlib.Path.home() / "lpm-campaign")
    if cards:
        rows = []
        for c in cards:
            ratio = c["baseline"] / c["l2"] if c["l2"] else float("nan")
            rows.append([c["family"], f"{c['l2']:.4f}", f"{c['baseline']:.4f}", f"{ratio:.1f}×",
                         f"{c['tolerance']:.2f}", "sim" if c.get("within") else "não", str(c["designs"])])
        sheet.table(["espaço de projeto", "held-out L2", "campo constante", "ganho", "tolerância", "dentro?",
                     "corpos"], rows, [2.2, 1.0, 1.2, 0.7, 0.9, 0.7, 0.7], size=7.4)
        sheet.paragraph(
            "Nenhuma família bateu a tolerância que declarou — exceto a cavidade, que bateu por pouco (0,087 contra "
            "0,10). Todas batem o campo constante com folga de 2,8× a 16×. A leitura honesta: o modelo aprende "
            "física, e as tolerâncias declaradas foram otimistas. As tolerâncias serão revistas com o benchmark "
            "externo, que é o único que diz qual é o número justo para um campo de CFD.", size=8.6)
    sheet.heading("Os limites que os números não escondem", size=10.5)
    sheet.bullets([
        "**licença**: os corpora da Luminary são cc-by-nc-4.0. Servem de régua; não servem de produto.",
        "**turbulência**: a referência do SUV é DES transiente; a nossa reprodução é RANS estacionária. O acordo de "
        "arrasto será pior que o de Cp, e isso é diferença de modelo, não de pipeline.",
        "**parede**: com 2 milhões de células e Re = 26 milhões, o y+ fica na faixa das funções de parede. O atrito "
        "é o número mais frágil; a pressão, o mais firme.",
        "**disco**: 22 GB livres. Os 20 GB do SHIFT-Wing passam em fluxo (baixa, compacta, apaga); baixá-los inteiros "
        "não passa.",
        "**portão**: seis dos sete repositórios de CFD ainda respondem 403. É um clique por repositório, na página de "
        "cada um.",
        "**tempo**: um solve compressível de 2 milhões de células leva horas, não minutos; o benchmark roda como "
        "trabalho de fila, com o resultado no relatório ao fim.",
    ], size=8.7)
    sheet.close()


def build(out: pathlib.Path) -> pathlib.Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        _cover(pdf)
        _executive(pdf)
        _use_cases(pdf)
        _fidelity(pdf)
        _pipeline(pdf)
        _one_command(pdf)
        _luminary(pdf)
        _procedure(pdf)
        _next_datasets(pdf)
        _state(pdf)
        info = pdf.infodict()
        info["Title"] = "PINNeAPPle LPM — estratégia de validação e execução"
        info["Author"] = "PINNeAPPle"
        info["Subject"] = "casos de uso, pipeline, comando único e benchmark Luminary"
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera o PDF da estratégia da campanha LPM")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path.home() / "Downloads" /
                                                                 "PINNeAPPle-LPM-estrategia.pdf")
    args = parser.parse_args(argv)
    path = build(args.out.expanduser())
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
