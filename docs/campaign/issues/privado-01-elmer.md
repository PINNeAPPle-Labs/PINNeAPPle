## O que é

O terceiro escopo do gêmeo: escrever o caso de magnetostática do Elmer (`.sif`) a partir das dimensões, como já é
feito para o escoamento (OpenFOAM) e a estrutura (CalculiX) em `app/gemeo/artefatos.py`.

## O que já está verificado

- A imagem `openeuler/elmer` tem `ElmerSolver` e `ElmerGrid` em `/opt/elmer/bin`.
- Ela **não** traz nenhum `.sif` de exemplo: a sintaxe do solver de magnetostática (`MagnetoDynamics2D`, corpo
  `WhitneyAVSolver`, malha em `mesh.names`) tem de ser escrita e depurada dentro do contêiner, não copiada.
- Foi por isso que o item não foi começado na madrugada de 30/11: pela metade, um gerador é pior que nenhum — ele
  passa a mentir com cara de pronto.

## Como fechar

1. Escrever o gerador em `app/gemeo/artefatos.py`, no mesmo molde dos outros dois solvers: dimensões e material
   entram, `.sif` + `mesh/` saem.
2. Conferir contra fórmula fechada, como os outros dois escopos fazem: **indutância de um solenoide**,
   `L = μ0 N² A / l`. É o caso com resposta exata e geometria que cabe num `.sif` de vinte linhas.
3. Registrar o número medido no cartão do gêmeo, do mesmo jeito que a perda de carga do tubo (19,7 %) e o vaso de
   pressão (1,2 %) estão registrados.

## Pronto quando

Um caso de solenoide roda de ponta a ponta dentro do contêiner e a indutância calculada bate com a fórmula dentro de
uma tolerância declarada, escrita no cartão com o valor medido.

## Onde está a fila pública

O item equivalente é o 8 da fila do repositório público (`PINNeAPPle-Labs/PINNeAPPle`,
`benchmarks/lpm_fila.py`), que guarda o porquê e o custo. Este aqui é o lugar do código, que é privado.
