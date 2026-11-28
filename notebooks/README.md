# Catálogo dos notebooks

Os notebooks `_colab.ipynb` são independentes: incorporam o código e solicitam os CSVs oficiais. A cópia modular da análise exploratória usa a instalação local do projeto.

| Pasta | Notebook | Finalidade | Execução |
|---|---|---|---|
| etapa1 | [01_analise_exploratoria.ipynb](etapa1/01_analise_exploratoria.ipynb) | Fonte modular do diagnóstico | Local, projeto instalado |
| etapa1 | [01_analise_exploratoria_colab.ipynb](etapa1/01_analise_exploratoria_colab.ipynb) | Diagnóstico independente | CPU, treino.csv |
| etapa2 | [02_preprocessamento_colab.ipynb](etapa2/02_preprocessamento_colab.ipynb) | Alternativas de preparação | CPU, treino.csv |
| etapa3 | [03_preprocessamento_ordenado_colab.ipynb](etapa3/03_preprocessamento_ordenado_colab.ipynb) | Estudo das oito etapas na ordem da professora | CPU, treino.csv |
| etapa3 | [03_comparacao_completa_ordem_professora_colab.ipynb](etapa3/03_comparacao_completa_ordem_professora_colab.ipynb) | Comparação atual: 75 ajustes e todos os modelos | GPU CUDA, treino.csv |
| etapa4 | [04_entrega_final_colab.ipynb](etapa4/04_entrega_final_colab.ipynb) | Explicabilidade, RF final e submissão | CPU; três CSVs oficiais |

Na Etapa 4, `REFAZER_COMPARACAO=True` também refaz os 75 ajustes e exige GPU. A execução padrão identifica os resultados comparativos como registrados e treina novamente a solução final.

## Estudos históricos

A pasta [etapa3/historico/](etapa3/historico/) preserva os experimentos de SVM, CUDA, RF, MLPs, PyTorch e a comparação anterior. Seus resultados pertencem ao protocolo descrito em cada notebook e não devem ser misturados às métricas da população deduplicada atual.

As cópias com saídas verificadas ficam em [entrega/](../entrega/). Para atualizar as fontes incorporadas, use os geradores indicados no [guia de execução](../docs/GUIA_EXECUCAO.md). Não é necessário copiar os módulos de `src/` para o Colab.
