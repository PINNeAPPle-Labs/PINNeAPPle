# Kit para publicar no LinkedIn

Tudo aqui foi gerado pelo pipeline deste repositório. Nada foi inventado e nada foi publicado automaticamente.

## Voz e identidade

Os materiais seguem a identidade e o discurso comercial da CHORDIQ (`chordiq.net`): fundo `#060910`, acento
`--chord #33c8b8`, sinal `--signal #e9a23d`, tipografia Archivo, e a mesma disciplina de texto do site — afirmação
curta, número com unidade, limite declarado antes que alguém pergunte. O vocabulário é o da casa: **Physics AI** é a
categoria, **VeriPhysics** é a verificação, **PINNeAPPle** é a base aberta, **PoC sem custo** é a porta de entrada
comercial. A chamada para ação do site é "Conversar sobre um projeto".

## O que postar

| arquivo | uso |
|---|---|
| `veriphysics_trust_1x1.mp4` | **o vídeo do post** (20 s, 1080×1080, com trilha) — formato quadrado ocupa mais tela no feed |
| `veriphysics_trust_9x16.mp4` | a mesma peça em vertical, para Reels/Shorts |
| `veriphysics_trust_short.mp4` | a mesma peça em 16:9, para o player do desktop |
| `veriphysics_trust_1080p.mp4` | o corte principal (73 s), para quem quer o argumento inteiro |
| `thumbnail.png` | capa/primeiro frame, para o post de imagem ou para o artigo |
| `post_pt.md` / `post_en.md` | o texto do post, com os números reais |

## Ordem sugerida

1. Poste o `1x1` com o `post_pt.md` (ou `post_en.md`).
2. No primeiro comentário, o link do repositório, do relatório e `chordiq.net`.
3. Se quiser um carrossel, use as figuras de `results/figures/`: `comparison_AB.png` (as duas respostas iguais),
   `checks_matrix_film.png` (a bateria de verificações, sem a linha "not run"), `fault_detection.png` (o que as
   verificações veem), `domain_film.png` (onde a evidência alcança).

## O que o vídeo mostra, em 20 s

1. "Both look right." — duas simulações do mesmo carro.
2. "Which one would you trust?" — o mesmo projeto, a mesma câmera, as oito verificações exigidas.
3. "A — approved. / B — rejected." — com a razão medida.
4. "Make it trustworthy." — CHORDIQ · PINNeAPPle · VeriPhysics.

## O que dizer se perguntarem

- Erro de arrasto do A: **2,5 %** contra a referência OpenFOAM feita para o estudo.
- Erro do B: **22,0 %**, com o campo de velocidade a **2,6 %** da referência — é o ponto do vídeo: o campo parece
  certo e o número não é.
- A referência também tem incerteza: **10,9 %** de mediana contra o túnel de vento de Ahmed et al. (1984), e até 47 %
  a 35°.
- Nada foi publicado nem enviado a cliente: é uma demonstração técnica com dados gerados aqui.

## Áudio

A trilha é sintetizada no próprio script (`_bed`, quatro acordes em seno) — sem licença de terceiros. Para publicar sem
som, regrave com `07_video.py --silent` e os mesmos stills.
