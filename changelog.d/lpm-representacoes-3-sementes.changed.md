- **A tela das representações ganha três sementes e o critério do protocolo, e a ordem que ela publicava era sorte de
  inicialização** (`benchmarks/lpm_encoder_compare.py`, esquema `encoder_compare/2`). `--replicates` (três, o padrão)
  refaz o mesmo split com as sementes `seed, seed+1, …` — o `train` já sabia fazer isso — e o módulo aplica a regra que
  o `protocolo-2027.md` travou: **uma diferença menor que o desvio entre sementes não é uma diferença**. Cada candidata
  sai com o veredicto par a par contra a representação de produção (`separável` / `dentro do ruído`), e com uma semente
  só o veredicto é `None`, não `False` — quem não tem a barra não afirma. No `pp_fin`, três sementes: `graph` 0,198 ±
  0,0042 · `deepsets` 0,202 ± 0,0034 · `spectral` 0,203 ± 0,0010 · `profile` 0,210 ± 0,0046. O `graph` era o **pior** da
  tabela de uma semente e é o melhor da de três (0,0043 contra barra 0,0042: separa por 2 %); o `profile` era "a
  alternativa barata que empata" e é **0,0078 pior**, acima da barra. A decisão de produção não muda e agora tem custo
  medido: o `graph` mede 2 % melhor e paga 2,1× a consulta e 6,6× o treino. De quebra, a linha do `profile` na tabela
  publicada não tinha rodada por trás — o relatório commitado registra o encoder com erro `37x64` (a largura do
  descritor, já corrigida em `profile_dim`), e esta é a primeira rodada que mede o `profile` de verdade no `pp_fin`.
