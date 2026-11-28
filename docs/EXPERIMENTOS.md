# Estudos e resultados preservados

O projeto evoluiu em etapas. As tabelas de uma rodada devem ser interpretadas dentro de sua população e protocolo; uma mudança de deduplicação também muda o conjunto avaliado.

| Estudo | População/protocolo | Local dos resultados |
|---|---|---|
| Diagnóstico inicial | Treino oficial: 69.833 linhas, sem alterar o CSV | [Resumo da Etapa 1](../output/pdf/etapa1_resumo.pdf) e notebooks da Etapa 1 |
| Comparações iniciais de preparação | Experimentos da Etapa 2, árvore e rede; divisões por grupos descritas no notebook | [Resumo da Etapa 2](../output/pdf/etapa2_resumo.pdf) e notebook da Etapa 2 |
| Classificadores históricos | 69.833 linhas; seleção interna e avaliação externa por grupos | [output/stage3/](../output/stage3/) |
| Ordem da professora | 105 ajustes: controles históricos e 19 candidatas em cinco folds; população deduplicada com 58.468 linhas | [output/preprocessamento_ordenado/](../output/preprocessamento_ordenado/) |
| Silhueta das origens | Amostras de treino/validação, sem escolher novos splits | [output/diagnostico_divisoes/](../output/diagnostico_divisoes/) |
| Todos os modelos no protocolo ordenado | 75 ajustes, 15 configurações, cinco folds comuns sobre 58.468 linhas | [output/comparacao_completa/](../output/comparacao_completa/) |
| RF final e explicabilidade | Cinco folds para permutação e ajuste final em todo o treino deduplicado | [output/etapa4/](../output/etapa4/) |

## Interpretação da comparação atual

A RF com sobreamostragem teve F1-macro médio de 0,863593; a RF com pesos, 0,861693. A diferença é pequena e não demonstra superioridade estatística. A equipe escolheu a RF com sobreamostragem após analisar a comparação. A rede PyTorch atingiu seu melhor F1 sem amostragem, mostrando que o efeito do balanceamento depende do algoritmo.

SVM linear, SVM RBF CPU/CUDA, MLP pequena, MLP profunda e rede PyTorch continuam na tabela e no código. CPU/CUDA da SVM são implementações da mesma família; as redes representam arquiteturas da família neural. O estudo satisfaz a comparação de três famílias de classificadores, sem tratar cada backend como um novo algoritmo.

Os resultados são exploratórios no treino já consultado durante o desenvolvimento. O teste oficial sem rótulos não foi usado para escolher técnicas ou parâmetros e não permite estimar suas métricas reais.

## Fontes e manutenção

Os [notebooks](../notebooks/README.md) incorporam as fontes locais para executar no Colab. Os arquivos de `src/` são a base de manutenção; `scripts/` contém seus geradores. Os agregados permanecem em `output/`, enquanto dados por linha, checkpoints e modelos ficam nas pastas ignoradas.

[DECISOES.md](DECISOES.md) registra as decisões em ordem temporal. O [guia antigo preservado](HISTORICO_EXECUCAO.md) descreve o estado anterior à reorganização; para executar a estrutura atual, use [GUIA_EXECUCAO.md](GUIA_EXECUCAO.md).
