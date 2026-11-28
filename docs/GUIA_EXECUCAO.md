# Guia de execução

Execute os comandos deste guia a partir da raiz do repositório. As bases oficiais ficam em `data/raw/`, ignorado pelo Git. Notebooks independentes do Colab também aceitam o upload dos arquivos quando necessário.

## Ambiente local

O ambiente de reprodução foi validado com Python 3.12.14. A instalação completa inclui análise, treino CPU, gráficos, execução de notebooks e a instalação editável dos módulos de `src/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Os perfis em `requirements/` preservam ambientes específicos:

| Arquivo | Finalidade |
|---|---|
| `analise.txt` | Versões históricas usadas na análise exploratória. |
| `treino-cpu.txt` | Bibliotecas científicas usadas nos ajustes CPU. |
| `reproducao.txt` | Treino CPU, gráficos e execução de notebooks. |

Para instalar somente um perfil, use `python -m pip install -r requirements/reproducao.txt -e .`. O perfil histórico de análise fixa outra versão do NumPy; use um ambiente separado se precisar reproduzir exatamente aquele ambiente.

Na validação local com processos concorrentes, usamos uma thread numérica por processo:

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
```

## Testes e conferência dos notebooks

```powershell
python -m unittest discover -s tests -v
python -m scripts.preparar_notebooks_etapa3 --check
```

O segundo comando confere as fontes incorporadas nos notebooks históricos. As cópias atuais são regeneradas pelos comandos da seção seguinte e validadas executando-as com os dados oficiais.

## Regenerar notebooks independentes

```powershell
python -m scripts.preparar_entrega_etapa1 --colab
python -m scripts.preparar_notebooks_etapa3
python -m scripts.preparar_notebook_preprocessamento
python -m scripts.preparar_notebook_comparacao_completa
python -m scripts.preparar_notebook_etapa4
```

Os geradores escrevem em `notebooks/`, conforme a etapa. Não apagam as cópias executadas de `entrega/`. O gerador da Etapa 4 usa o notebook da comparação completa, portanto execute-o depois do gerador correspondente.

O notebook modular da Etapa 1 pode ser aberto em `notebooks/etapa1/`; ele encontra a raiz do projeto e lê `data/raw/treino.csv`. As versões `_colab.ipynb` incluem o código e dispensam a instalação editável ou módulos externos.

## Experimentos de pré-processamento

```powershell
python -m comparar_preprocessamento_ordenado --dados data/raw/treino.csv
python -m scripts.relatar_preprocessamento_ordenado
python -m diagnostico_divisoes_silhueta --dados data/raw/treino.csv
```

O estudo ordenado tem 105 ajustes: controles históricos e 19 candidatas sobre a população deduplicada. O diagnóstico de silhueta compara a origem treino/validação e não altera as divisões ou seleciona atributos do teste oficial.

## Comparação completa dos classificadores

Em Linux com GPU NVIDIA ou em uma sessão Colab com GPU:

```bash
python -m scripts.executar_comparacao_completa --dados data/raw/treino.csv
```

O executor prepara ambientes separados para CPU, cuML e PyTorch, usa as mesmas matrizes por fold/versão e confere todos os 75 ajustes antes de consolidar. A RF ponderada usa somente a versão sem amostragem. A SVM CUDA chama cuML diretamente, sem fallback para CPU.

No Windows, o treino CPU e PyTorch nativo pode ser executado separadamente; cuML exige Linux/WSL2 compatível. Para uso orientado, prefira o notebook independente com GPU, que reúne a preparação do ambiente. As bibliotecas CUDA não integram os requisitos CPU.

Para conferir checkpoints e recalcular métricas/gráficos sem novos ajustes:

```powershell
python -m scripts.verificar_comparacao_completa --dados data/raw/treino.csv
python -m comparacao_completa_modelos --acao resumir
python -m scripts.relatar_comparacao_completa
```

Esses comandos precisam dos checkpoints completos em `temp/comparacao_completa/`. Um checkout novo contém somente os agregados públicos; execute os treinos para criar checkpoints. Os hashes verificam dados, fontes e ambientes. Se alterar a configuração, use outro destino em vez de reutilizar caches incompatíveis.

## Explicabilidade e submissão final

```powershell
python -m etapa4_final --acao explicar --treino data/raw/treino.csv
python -m etapa4_final --acao final --treino data/raw/treino.csv --teste data/raw/teste_sem_rotulo.csv --modelo-submissao data/raw/modelo_de_submissao.csv
python -m scripts.relatar_etapa4
```

O treino final usa os dados oficiais deduplicados e a RF aprovada, sem escolher novos parâmetros pelo teste. A saída é `entrega/etapa4/submissao_3.csv`, com IDs e ordem preservados. Esse arquivo e o modelo serializado ficam fora do Git. O gabarito do teste é necessário para calcular métricas oficiais; as contagens de previsões não substituem essas métricas.

No notebook final, a execução padrão usa CPU. Ativar `REFAZER_COMPARACAO=True` exige GPU e também refaz todos os modelos. Variáveis opcionais para automação local:

| Variável | Uso |
|---|---|
| `NSLKDD_TREINO` | Caminho do treino oficial. |
| `NSLKDD_TESTE` | Caminho do teste sem rótulos, na Etapa 4. |
| `NSLKDD_MODELO_SUBMISSAO` | Modelo oficial com IDs. |
| `NSLKDD_DESTINO` | Checkpoints da comparação completa no notebook da Etapa 3. |
| `NSLKDD_COMPARACAO` | Checkpoints opcionais da comparação no notebook final. |
| `NSLKDD_DESTINO_ETAPA4` | Pasta de trabalho e caches do notebook final. |

No Colab, monte o Drive antes de apontar variáveis para pastas persistentes. Não publique checkpoints: eles contêm dados por linha.

## Artigo e PDFs

O artigo atual é mantido em [relatorio_sbc/](relatorio_sbc/README.md), usando o template SBC. Atualize suas tabelas a partir dos agregados:

```powershell
python -m scripts.preparar_relatorio_sbc
python -m scripts.preparar_relatorio_sbc --compilar
```

O segundo comando requer Tectonic, pode baixar recursos LaTeX na primeira execução e grava o relatório em `output/pdf/relatorio_final.pdf`. É possível compilar a pasta do artigo no Overleaf. O gerador ReportLab `scripts/preparar_relatorio_final.py` preserva a versão anterior do relatório e não é o gerador do artigo SBC; seus arquivos são gravados nas pastas de histórico.

## Experimentos históricos

Os notebooks de [etapa3/historico/](../notebooks/etapa3/historico/) e o módulo `stage3_comparison` preservam a comparação anterior. Ela usa outra população/protocolo e seus F1 não entram na tabela atual. As decisões e limitações estão em [EXPERIMENTOS.md](EXPERIMENTOS.md) e [DECISOES.md](DECISOES.md).
