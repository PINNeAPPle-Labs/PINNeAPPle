"""O inventário de fidelidade mora na biblioteca: o catálogo é dela, e o Studio o lê de lá.

Este arquivo é o atalho de linha de comando para o módulo que fica em :mod:`pinneapple_neural.lpm_fidelity`, onde a
classe de cada família, o que a tornaria uma solução real e o custo por projeto estão — porque não é só um documento:
:mod:`pinneapple_neural.lpm_routes` decide as rotas do Studio a partir destes mesmos dados.

    python -m benchmarks.lpm_fidelity
"""
from __future__ import annotations

from pinneapple_neural.lpm_fidelity import (  # noqa: F401  (reexportado: quem já importava daqui continua)
    TIERS,
    VERDICTS,
    by_tier,
    summary,
)


def main() -> int:
    from pinneapple_neural.lpm_fidelity import main as _main

    return _main()


if __name__ == "__main__":
    raise SystemExit(main())
