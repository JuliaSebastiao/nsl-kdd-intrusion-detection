# Detecção de intrusão em redes com NSL-KDD

Projeto da disciplina de **Inteligência Artificial da PUC Minas**, desenvolvido pelo Grupo 3. O objetivo é investigar os dados oficiais da competição, comparar escolhas de pré-processamento e avaliar classificadores capazes de distinguir conexões `normal` e `anomaly`.

O projeto reúne as quatro etapas do trabalho: análise exploratória, pré-processamento, comparação de modelos e preparação da solução para a competição. As decisões e os resultados de todos os modelos permanecem disponíveis, incluindo os experimentos históricos.

## Organização do repositório

```text
├── src/             # Dados, pré-processamento, modelos e experimentos
├── scripts/         # Geração de notebooks/relatórios e verificações
├── notebooks/       # Notebooks de estudo, separados por etapa
│   ├── etapa1/
│   ├── etapa2/
│   ├── etapa3/      # Comparação atual e estudo da ordem das técnicas
│   │   └── historico/
│   └── etapa4/
├── docs/            # Decisões, guias e fontes do artigo SBC
├── output/          # Tabelas, métricas, gráficos e PDFs gerados
├── entrega/         # Cópias executadas dos notebooks e arquivos de entrega
├── requirements/    # Dependências dos ambientes de análise e treinamento
├── tests/           # Testes de dados, avaliação e reprodução
├── data/raw/        # Arquivos oficiais locais, ignorados pelo Git
└── temp/            # Checkpoints, modelos e intermediários locais
```

O [mapa dos módulos](docs/ARQUITETURA.md) explica onde cada parte do código está. Para comandos, dependências e geração de artefatos, consulte o [guia de execução](docs/GUIA_EXECUCAO.md).

## Por onde começar

| Etapa | Conteúdo | Notebook principal | Resultados |
|---|---|---|---|
| 1 | Diagnóstico, classes, ausências, inconsistências e redundâncias | [Análise exploratória](notebooks/etapa1/01_analise_exploratoria_colab.ipynb) | [Resumo da Etapa 1](output/pdf/etapa1_resumo.pdf) |
| 2 | Comparação de imputação, codificação, escalas, balanceamento e redução | [Pré-processamento](notebooks/etapa2/02_preprocessamento_colab.ipynb) | [Resumo da Etapa 2](output/pdf/etapa2_resumo.pdf) |
| 3 | Comparação de todos os modelos no protocolo da professora | [Comparação completa](notebooks/etapa3/03_comparacao_completa_ordem_professora_colab.ipynb) | [Métricas e discussão](output/comparacao_completa/diagnostico.md) |
| 4 | Explicabilidade, treino final e previsões para a competição | [Solução final](notebooks/etapa4/04_entrega_final_colab.ipynb) | [Diagnóstico final](output/etapa4/diagnostico.md) |

O [catálogo de notebooks](notebooks/README.md) inclui o estudo complementar da ordem do pré-processamento e os notebooks históricos de SVM, Random Forest e redes neurais. As cópias com saídas verificadas ficam em [entrega/](entrega/).

## Executar no Google Colab

Os notebooks com sufixo `_colab.ipynb` incorporam as funções necessárias e dispensam clonar o projeto. Faça upload do notebook desejado, escolha **Executar tudo** e forneça os arquivos oficiais quando solicitados.

- Etapas 1 a 3: usam somente `treino.csv`.
- Etapa 4: também usa `teste_sem_rotulo.csv` e `modelo_de_submissao.csv`.
- A comparação completa com SVM CUDA e PyTorch exige GPU. O treino final da RF usa CPU.

A [cópia executada da entrega final no Colab](https://colab.research.google.com/github/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/main/entrega/etapa4/04_entrega_final_colab.ipynb) mostra os resultados registrados dos concorrentes e gera novamente a submissão. A opção `REFAZER_COMPARACAO=True` repete os 75 ajustes com GPU. A validação foi feita em kernels locais; instalação e upload em uma sessão nova da nuvem não foram executados.

## Executar localmente

Use **Python 3.12**, preferencialmente 3.12.14, e execute os comandos a partir da raiz:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

A instalação editável configurada em `pyproject.toml` permite importar os módulos de `src/`. Para repetir um experimento, gerar notebooks ou preparar o artigo, siga o [guia de execução](docs/GUIA_EXECUCAO.md).

## Dados e protocolo

Coloque em `data/raw/` os três arquivos disponibilizados pela professora: `treino.csv`, `teste_sem_rotulo.csv` e `modelo_de_submissao.csv`. O projeto usa essa versão oficial do Canvas. Os CSVs, modelos serializados, checkpoints e previsões por ID ficam fora do Git.

O protocolo atual limpa por regras fixas e deduplica as entradas corrigidas mais classe antes da validação, preservando rótulos conflitantes. Os 58.468 registros resultantes são avaliados nos mesmos cinco folds por grupos. As etapas seguem a ordem da professora e aprendem parâmetros somente no treino; validação e teste recebem as transformações correspondentes, preservando suas linhas.

Foram comparados Random Forest, SVM linear e RBF em CPU/CUDA, MLP pequena, MLP profunda e rede PyTorch. A solução aprovada é **Random Forest com sobreamostragem 0,5**, F1-macro médio de **0,863593 ± 0,005100**. Todos os resultados estão em [output/](output/); as rodadas históricas com outra população/protocolo são identificadas separadamente.

O teste oficial não possui rótulos. Suas previsões não permitem calcular o F1, a precisão ou o recall oficiais; essas métricas e o ranking dependem da professora.

## Documentação e entrega

- [Decisões metodológicas](docs/DECISOES.md): escolhas aprovadas, evidências e limitações.
- [Guia de execução](docs/GUIA_EXECUCAO.md): instalação, experimentos, notebooks e relatórios.
- [Mapa do código](docs/ARQUITETURA.md): responsabilidades dos módulos.
- [Histórico dos experimentos](docs/EXPERIMENTOS.md): protocolos e resultados preservados.
- [Artigo SBC](docs/relatorio_sbc/README.md): fontes LaTeX e geração das tabelas.
- [Relatório final SBC](output/pdf/relatorio_final.pdf): versão aprovada, com o link do GitHub e a declaração conjunta de apoio.

A submissão local é `entrega/etapa4/submissao_3.csv`, ignorada pelo Git. O notebook final deve reproduzi-la byte a byte. O envio no Canvas e a apresentação são feitos pela equipe.

**Equipe:** Davi Lucas Dias Morais; Gabriel Marques Fantini; Julia Nathalia Sebastião Pinto; Thiago Tavares Willcox Noronha; Túlio Geraldo da Costa Silva. **Professora:** Cristiane Neri Nobre.
