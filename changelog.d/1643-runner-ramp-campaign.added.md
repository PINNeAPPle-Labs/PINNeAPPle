O experimento das rampas do canal de corrida é agora um pipeline executável da biblioteca
(`pinneapple_simulation.pipelines.runner_ramp_campaign`), em vez de depender dos scripts de um estudo de CFD em outro
repositório. `plano()` devolve um dicionário determinístico — casos, geometria, validação do CAD contra as alturas
publicadas, malha e refino, as oito linhas de amostragem com a sua distância à entrada, janelas de tempo, entrada e as
funções de pós-processamento — sem tocar em solver nenhum, e `digesto(plano())` é o mesmo nos dois lados: é ele que
prova que dois lados rodam o mesmo experimento. `executar()` diz o que falta quando o solver não está instalado em vez
de fingir sucesso. `REFERENCIA_R0` e `comparar_referencia()` trazem os quatro picos de k que a campanha mediu, com a
tolerância declarada, e tratam um número não medido como ausente — nunca como dentro da tolerância.
