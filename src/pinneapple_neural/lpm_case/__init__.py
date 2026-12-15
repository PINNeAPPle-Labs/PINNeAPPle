"""A camada de **caso** da campanha LPM: geometria, superfícies, componentes, materiais, malha, amostragem e execução.

As famílias de :mod:`pinneapple_neural.lpm_families` nascem de uma forma fechada, e é isso que torna o campo delas
exato — e também o que as limita. Uma peça de cliente não é uma fórmula: chega como STL ou STEP, tem superfícies com
nome (a parede, a entrada, a saída), pode ser uma montagem de dois materiais e precisa de uma malha que o solver aceite.
Este pacote é a camada que faltava entre o arquivo que o cliente manda e a linha do dataset:

``case``
    o vocabulário comum — :class:`~.case.CaseDefinition` com superfícies nomeadas, componentes, materiais e condições
    de contorno, validado antes de qualquer coisa ser resolvida, e com um identificador de conteúdo que é a chave de
    cache e a defesa contra duplicata;
``cad``
    geração paramétrica 2-D e 3-D e importação de CAD (STL/OBJ/PLY/MSH por meshio, STEP/IGES pelo kernel OCC do
    gmsh), sempre com as superfícies identificadas — as da parametrização quando ela as conhece, as inferidas da malha
    quando o corpo veio de um arquivo;
``meshing``
    geração, conversão, refinamento e particionamento de malha, nos três tipos que os solvers pedem (estruturada,
    não estruturada, híbrida), com os requisitos de cada solver declarados em vez de descobertos na hora do erro;
``quality``
    métricas de qualidade por elemento, elementos degenerados, volumes negativos, conectividade — e o estudo de
    independência de malha com o Grid Convergence Index de Roache;
``doe``
    o desenho de experimentos padronizado (LHS, Sobol, grade, aleatório, fatorial completo) com restrições físicas, a
    taxa de aceitação medida, e a interface de amostragem adaptativa / aprendizado ativo;
``runner``
    a execução da cadeia geometria → malha → configuração → solver → extração → armazenamento, em paralelo local, com
    cache por conteúdo, prevenção de duplicatas, timeout, retry, cancelamento, checkpoint, retomada, log por caso e
    isolamento de cada simulação num processo filho;
``regression``
    o conjunto pequeno de corpos válidos e inválidos — aberto, não-manifold, degenerado, invertido, em milímetros,
    com peças que se atravessam — com o veredito esperado escrito ao lado;
``demo``
    a referência barata que fecha a corrente em segundos (condução estacionária na malha do caso), e que é o contrato
    do escritor de caso de qualquer solver de verdade;
``openfoam``
    o caso do OpenFOAM escrito, rodado e lido a partir do :class:`~.case.CaseDefinition`: ``polyMesh`` com as faces
    orientadas por geometria, os dicionários, os campos, a turbulência RAS quando o caso pede, a partição entregue
    pronta ao ``decomposePar`` e o caso multirregião com a interface acoplada entre as peças;
``calculix``
    o mesmo para o estrutural, em deck ``*INP``: nós, elementos, conjuntos por superfície e carga nodal consistente,
    com o deslocamento e a tensão lidos de volta do ``.dat`` e do ``.frd``.

O que este pacote **não** faz: ele não inventa a física. Um caso sem referência continua sem referência; o que ele
garante é que a geometria que chegou é um corpo, que a malha que saiu serve ao solver que vai resolvê-la, que o número
de um estudo de malha diz se o campo está convergido, e que um caso que morreu não leva a campanha junto.
"""
from __future__ import annotations

from .case import (
    BC_KINDS,
    CASE_SCHEMA,
    MATERIAL_PROPERTIES,
    SURFACE_KINDS,
    BoundaryCondition,
    CaseDefinition,
    Component,
    EdgeMesh,
    GeometryRejected,
    Material,
    MeshSpec,
    Surface,
    SurfaceMesh,
    identify,
    identify_edges,
    identify_surfaces,
    surface_kinds_for,
)

__all__ = [
    "BC_KINDS",
    "CASE_SCHEMA",
    "MATERIAL_PROPERTIES",
    "SURFACE_KINDS",
    "BoundaryCondition",
    "CaseDefinition",
    "Component",
    "EdgeMesh",
    "GeometryRejected",
    "Material",
    "MeshSpec",
    "Surface",
    "SurfaceMesh",
    "identify",
    "identify_edges",
    "identify_surfaces",
    "surface_kinds_for",
]
