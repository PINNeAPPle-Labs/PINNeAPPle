# Jinx: satélite de 200 kg em órbita de 500 km

Simulação conceitual do lançamento de um satélite de 200 kg a uma órbita circular de 500 km, feita com o
`pinneapple_simulation.launch`. O foguete usa os dados do Jinx, veículo lançador projetado no trabalho de graduação de
Octávio A. B. Ferreira (EEL-USP, 2021).

**É um estudo de conceito. O foguete não foi validado e não deve ser usado como projeto.**

## Resultado

| | |
|---|---|
| Órbita alvo | 500 km, circular |
| **Órbita atingida** | **499 x 500 km** |
| Tempo até a órbita | 536 s |
| Massa na decolagem | 29.900 kg |
| Propelente restante | 153 kg, no motor de alinhamento |
| Pressão dinâmica máxima | 60 kPa |

## Como rodar

```bash
python examples/rocket_launch/05_jinx_tcc.py --telas        # 200 kg, com voo 3D e painel
python examples/rocket_launch/05_jinx_tcc.py --carga 300    # 300 kg, a carga do trabalho original
```

Os resultados ficam em `examples/rocket_launch/_out/jinx_200kg/`: `painel.html`, `globe/index.html`,
`vehicle/index.html`, `comparacao.png` e `resultado.json`.

## Modelo de voo

- Três graus de liberdade (3DOF), com empuxo, arrasto, gravidade e rotação da Terra.
- Atmosfera padrão US Standard Atmosphere 1976, sem vento.
- Dois estágios sólidos, subida sem motor até 500 km e um motor de alinhamento que torna a órbita circular.

A biblioteca e o exemplo original são do PINNeAPPle. Este estudo acrescenta os dados do Jinx, o ajuste da trajetória
e a comparação com o trabalho original.

## Diferenças em relação ao trabalho original

| | Trabalho | Esta simulação |
|---|---|---|
| Carga útil | 300 kg | 200 kg |
| Velocidade orbital a 500 km | 7.850 m/s | 7.617 m/s |
| Tempo até a órbita | 235 s | 536 s |
| Aceleração no fim do 1º estágio | limite de 3 g | 4,6 g |
| Aceleração no fim do 2º estágio | limite de 3 g | 25 g |
| Propelente queimado no 1º estágio | 17 t no texto, cerca de 9 t na Figura 4.3 | 17 t |

Com 300 kg, a simulação também chega à órbita (500 x 509 km), com 70 kg de propelente restante.

## Limitações

- **Aceleração alta demais.** Com os empuxos informados, o 2º estágio chega a 25 g e o motor de alinhamento a 50 g. O
  limite do próprio trabalho é 3 g. Seria preciso reduzir o empuxo e queimar por mais tempo.
- **Dados supostos**, porque o trabalho não informa: massa da estrutura (10 % do propelente), coifa (50 kg), local de
  lançamento (Alcântara), curva de inclinação da subida, massa seca e impulso específico do motor de alinhamento.
- **Dados lidos de gráfico**, portanto aproximados: propelente (900 kg) e tempo de queima (10 s) do motor de
  alinhamento.
- **Comprimento dos estágios:** o trabalho informa só o total, 19,5 m. A divisão (10,3 m, 7,1 m e 2,1 m com a coifa)
  foi medida na Figura 4.11 e serve apenas para o desenho 3D; não altera o voo.
- **Arrasto:** usa a curva genérica da biblioteca, não a do Jinx.
- **Separação:** o 2º estágio liga logo após o 1º; a pausa de 20 s do trabalho não é simulada.
- **Fora do modelo:** vento, cargas na estrutura, aquecimento, erros de navegação e falhas de motor.

## Referência

FERREIRA, Octávio Augusto Bogarim. *Jinx: veículo lançador de microssatélites*. Trabalho de Graduação (Engenharia
Física), Escola de Engenharia de Lorena, Universidade de São Paulo, Lorena, 2021.
