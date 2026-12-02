- **A tolerância do `pp_airfoil` deixa de ser herdada e passa a ser uma decisão medida: 0,05 → 0,13**
  (`pinneapple_neural/lpm_families.py`, cartão de `~/lpm-campaign/pp_airfoil` reescrito por
  `benchmarks/lpm_tolerance_rebuild`). O 0,05 que estava lá era o **valor de fábrica do `FieldFamily`**: o cartão nunca
  teve `tolerance_note`, e ninguém o defendeu porque ninguém o escreveu. Nesta família ele mede a coisa errada — o
  relativo por desenho divide pela norma do **próprio** alvo, que vai de 1,48 a 141,64 nos 900 corpos de teste (razão
  96×), com o erro absoluto plano em ângulo de ataque (correlação +0,00) e o relativo por desenho em −0,80 com ele. Na
  escala comum aos desenhos a mesma cauda é 0,1513, e a correlação com α cai para +0,00. A tolerância passa a responder
  ao número agrupado (0,1076, ou 0,1071 dentro do envelope) e vale **0,13** porque é o pior dos dois cartões da mesma
  receita (0,1076 e 0,1235) mais os mesmos 5 % de folga do `pp_car` — uma afirmação sobre a reprodutibilidade da
  família, não sobre a sorte de uma semente. Nenhum número medido mudou: `relative_l2` 0,1076, p90 por desenho 0,599,
  e o portão de acurácia continua `failed` no pior corpo amostrado. `lpm_tolerance_rebuild` recusa gravar quando o modelo
  salvo não reproduz o número do cartão (aqui a diferença foi 2·10⁻⁸, float32) e passou a copiar para o cartão as duas
  leituras da cauda que um cartão recém-treinado já traz — sem elas a nota da tolerância não é conferível.
