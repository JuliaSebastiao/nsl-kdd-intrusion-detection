# Mapa do código

Os módulos reutilizáveis ficam em `src/`. Os nomes dos módulos foram preservados para manter os imports dos notebooks independentes e a identificação das fontes dos experimentos.

## Dados e pré-processamento

| Módulo | Responsabilidade |
|---|---|
| [preprocessamento.py](../src/preprocessamento.py) | Diagnóstico exploratório: domínios, ausências, duplicatas, associações e redundâncias. |
| [dados_etapa2.py](../src/dados_etapa2.py) | Leitura oficial, correções determinísticas, representações A/B/C e grupos de entradas iguais. |
| [tecnicas_etapa2.py](../src/tecnicas_etapa2.py) | Técnicas compartilhadas pelos experimentos históricos das etapas 2 e 3. |
| [preprocessamento_ordenado.py](../src/preprocessamento_ordenado.py) | Pipeline com oito etapas auditadas; ajuste no treino e transformação preservando validação/teste. |

## Classificadores e avaliação

| Módulo | Responsabilidade |
|---|---|
| [comparar_preprocessamento_ordenado.py](../src/comparar_preprocessamento_ordenado.py) | Estudo das técnicas na ordem da professora e controles históricos. |
| [comparacao_completa_modelos.py](../src/comparacao_completa_modelos.py) | Matrizes comuns, treinamento CPU, métricas e consolidação dos 75 ajustes. |
| [svm_cuda_comparacao_completa.py](../src/svm_cuda_comparacao_completa.py) | Worker cuML direto para a SVM RBF em GPU. |
| [rede_profunda_comparacao.py](../src/rede_profunda_comparacao.py) | Rede PyTorch CUDA, retropropagação e histórico de 120 épocas. |
| [recursos_comparacao_gpu.py](../src/recursos_comparacao_gpu.py) | Lock compartilhado que serializa os ajustes na GPU. |
| [diagnostico_divisoes_silhueta.py](../src/diagnostico_divisoes_silhueta.py) | Diagnóstico descritivo da separação geométrica das origens treino/validação. |
| [stage3_evaluation.py](../src/stage3_evaluation.py) | Métricas, classificadores, validação por grupos e infraestrutura histórica. |
| [stage3_comparison.py](../src/stage3_comparison.py) | Comparação histórica com seleção interna e avaliação externa por grupos. |

## Solução escolhida

[etapa4_final.py](../src/etapa4_final.py) concentra a RF aprovada, explicabilidade, ajuste em todo o treino e geração/validação de `submissao_3.csv`. O ID é preservado na saída e excluído das entradas. O teste oficial recebe apenas as transformações ajustadas no treino.

## Geradores e utilitários

`scripts/` contém os geradores `preparar_*`, os relatórios `relatar_*`, o orquestrador da comparação e a auditoria dos resultados. Execute-os da raiz com `python -m scripts.nome_do_modulo`.

Os geradores buscam as fontes por `scripts/_projeto.py` e incorporam o código nos notebooks do Colab. Durante a execução independente, os arquivos são reconstruídos numa pasta temporária do notebook; o usuário fornece somente as bases necessárias.

As tabelas e figuras ficam em `output/`. Os notebooks editáveis ficam em `notebooks/`, e as cópias executadas, em `entrega/`. As fontes do artigo SBC ficam em `docs/relatorio_sbc/`; seus valores são obtidos dos CSVs agregados, evitando transcrição manual.
