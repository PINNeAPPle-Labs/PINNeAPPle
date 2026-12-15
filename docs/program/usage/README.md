# Usage templates, one per phase

One file per phase of the 44-phase program: what it gives you, the code that uses it, what to expect, and
where it lives. Every Python block is **executed** by `scripts/program/usage_check.py`; a block that needs
software this repository does not ship says so above itself with `<!-- requires: … -->`.

```bash
python scripts/program/usage_check.py            # run every template
python scripts/program/usage_check.py --list     # what each one needs
python scripts/program/usage_guide.py --out guia.pdf   # the whole set as one document
```

| Phase | Use case | What it answers |
| --- | --- | --- |
| [01](01-infrastructure-audit.md) | Infrastructure audit | o estado do programa como arquivo verificado, não como memória |
| [02](02-unified-domain-api.md) | Unified Domain API | o domínio, os sistemas de coordenadas e a interface entre subdomínios, num só lugar |
| [03](03-unified-geometry-api-cad.md) | Unified Geometry API (CAD) | geometria CAD com verificação de desenho: contornos fechados, dimensões e ida-e-volta de STEP |
| [04](04-unified-mesh-api.md) | Unified Mesh API | malha: o container e o gmsh atrás do mesmo nome, com qualidade e conversão entre formatos |
| [05](05-unified-problem-specification.md) | Unified Problem Specification | a especificação do problema, recusada antes de rodar quando se contradiz ou está subdeterminada |
| [06](06-unified-solver-api.md) | Unified Solver API | um contrato de resultado para solver clássico, neural e externo, com cancelamento e checkpoint |
| [07](07-openfoam-fenicsx-calculix-end-to-end.md) | OpenFOAM, FEniCSx and CalculiX end to end | OpenFOAM, FEniCSx e CalculiX de ponta a ponta, e BLOCKED quando o backend não existe |
| [08](08-numerical-and-algebraic-methods.md) | Numerical and algebraic methods | álgebra linear e famílias numéricas: LU, QR, Cholesky, CG, GMRES, BiCGSTAB, e o que cada uma exige |
| [09](09-automatic-solver-selection.md) | Automatic solver selection | escolha automática de solver a partir da especificação e do que esta máquina realmente tem |
| [10](10-unified-dataset-api.md) | Unified Dataset API | o dataset físico como um schema, com os sete portões e os formatos que esta instalação lê |
| [11](11-parametric-simulation-factory.md) | Parametric simulation factory | a fábrica paramétrica: DOE até solver até dataset de estudo, com orçamento medido |
| [12](12-unified-surrogate-api.md) | Unified Surrogate API | uma porta para 107 arquiteturas: build, train, predict, evaluate, save, load, export |
| [13](13-architecture-capability-registry.md) | Architecture capability registry | o registro de capacidades: o que cada arquitetura aceita, medido e não declarado |
| [14](14-multi-architecture-benchmark.md) | Multi-architecture benchmark | comparação de arquiteturas com sementes e portões de verificação |
| [15](15-autosurrogate-and-hpo.md) | AutoSurrogate and HPO | busca automática de arquitetura e hiperparâmetros dentro de um orçamento declarado |
| [16](16-loss-factory.md) | Loss factory | a fábrica de perdas: termos de PDE, contorno, energia, simetria, e o balanceador |
| [17](17-data-splitting-and-generalization.md) | Data splitting and generalization | separação de dados sem vazamento: por parâmetro, por tempo, por fidelidade, e domínio de operação |
| [18](18-veriphysics-end-to-end.md) | VeriPhysics end to end | VeriPhysics: verificação numérica, validação de modelo e aceitação de aplicação, estágio por estágio |
| [19](19-universal-external-model-adapter.md) | Universal external model adapter | adaptador universal para modelo externo, com a interface que ele tem de cumprir |
| [20](20-uncertainty-quantification-engine.md) | Uncertainty quantification engine | quantificação de incerteza: ensembles, MC dropout, conformal |
| [21](21-uncertainty-calibration-and-propagation.md) | Uncertainty calibration and propagation | calibração e propagação da incerteza até a grandeza que o cliente lê |
| [22](22-unified-inverse-api.md) | Unified inverse API | inversão de parâmetros e campos atrás de uma API só |
| [23](23-automatic-inverse-method-selection.md) | Automatic inverse method selection | escolha automática do método inverso, com o motivo de cada candidato |
| [24](24-inverse-design-and-optimization.md) | Inverse design and optimization | projeto inverso e otimização sobre o surrogate |
| [25](25-unified-digital-twin-api.md) | Unified Digital Twin API | gêmeo digital: o estado, a previsão e a assimilação num objeto |
| [26](26-data-assimilation-and-sensor-integration.md) | Data assimilation and sensor integration | assimilação de dados e sensores, incluindo sensor que chega fora de ordem |
| [27](27-hierarchical-and-multiphysics-twins.md) | Hierarchical and multiphysics twins | gêmeos hierárquicos e multifísica |
| [28](28-unified-visualization-api.md) | Unified visualization API | visualização: campo, comparação de soluções e o que esta instalação consegue renderizar |
| [29](29-blender-and-three-js-integration.md) | Blender and Three.js integration | Blender e Three.js a partir da mesma cena |
| [30](30-automated-report-engine.md) | Automated report engine | relatório automático com evidência: cada número rastreável à fonte |
| [31](31-model-registry-and-inference-api.md) | Model registry and inference API | registro de modelos e API de inferência |
| [32](32-pinneapple-studio-integration.md) | PINNeAPPle Studio integration | o PINNeAPPle Studio consumindo a biblioteca sem reimplementar nada |
| [33](33-multiphysics-coupling-engine.md) | Multiphysics coupling engine | acoplamento multifísica: portas, componentes e o sistema que os fecha |
| [34](34-engineering-knowledge-engine.md) | Engineering knowledge engine | motor de conhecimento de engenharia: o que a biblioteca sabe sobre o caso |
| [35](35-design-space-exploration.md) | Design space exploration | exploração do espaço de projeto |
| [36](36-active-learning-and-multi-fidelity.md) | Active learning and multi-fidelity | aprendizado ativo e multifidelidade |
| [37](37-workflow-orchestration.md) | Workflow orchestration | orquestração de fluxo de trabalho |
| [38](38-distributed-computing.md) | Distributed computing | computação distribuída: alvo local, shell e ssh, com a disponibilidade medida antes de usar |
| [39](39-continual-learning-and-model-lifecycle.md) | Continual learning and model lifecycle | aprendizado contínuo e ciclo de vida do modelo |
| [40](40-deployment-and-serving.md) | Deployment and serving | serviço: schema de entrada, recusa de unidade errada e as quatro respostas de uma fronteira |
| [41](41-engineering-asset-registry.md) | Engineering asset registry | registro de ativos de engenharia |
| [42](42-engineering-component-library.md) | Engineering component library | biblioteca de componentes de engenharia (tubo, trocador, perfil de pressão) |
| [43](43-experimental-validation-and-metrology.md) | Experimental validation and metrology | validação experimental e metrologia |
| [44](44-scientific-discovery.md) | Scientific discovery | descoberta científica: EDL, SINDy, PDE-FIND e o teste dimensional |
