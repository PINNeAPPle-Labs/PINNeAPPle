"""A folha A4 e os seus verbos, para os documentos do LPM: título, parágrafo, tabela, figura e nota.

O gerador da estratégia tinha tudo isto dentro de si; o segundo documento precisa do mesmo e de nada daquele, então o
maquinário passou a viver aqui. O que ele resolve é a parte chata: um cursor vertical que sabe quebrar a página antes de
escrever, uma tabela que quebra linha por célula e de página por linha, e uma nota em vermelho que não pode ser cortada.

A largura média de um caractere é ``CHAR_W``, medida na DejaVu Sans do matplotlib: sem ela, ``chars = width/(size*0.0047)``
pede dez vezes mais linhas do que cabem e o documento sai com quarenta e quatro páginas de uma coluna.
"""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

__all__ = ["INK", "BLUE", "RUST", "GREY", "LIGHT", "PAGE", "Sheet", "pipeline_diagram"]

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


def pipeline_diagram(axis) -> None:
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
