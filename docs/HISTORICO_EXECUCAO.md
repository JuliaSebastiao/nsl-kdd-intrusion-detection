# Guia anterior à reorganização

> Documento histórico preservado. As instruções abaixo descrevem fases anteriores do projeto e podem citar caminhos antigos ou situações já encerradas. Para a estrutura atual, use [GUIA_EXECUCAO.md](GUIA_EXECUCAO.md) e o [README](../README.md).

# NSL-KDD: Detecção de Intrusão em Redes

Projeto acadêmico da competição de IA. A primeira entrega é um relatório em PDF com o diagnóstico da base oficial do Canvas e o link para o notebook no GitHub, conforme o formato confirmado pela equipe.

## Entrega final: RF escolhida e todos os modelos preservados

A equipe escolheu **Random Forest com sobreamostragem 0,5**, seguindo o protocolo da ordem da professora. O [relatório final de cinco páginas](../output/pdf/relatorio_final.pdf) apresenta todas as 15 configurações da reavaliação, as 19 alternativas de pré-processamento, as justificativas e a explicabilidade. Os experimentos anteriores continuam disponíveis; escolher a RF não remove os códigos ou resultados de SVM CPU/CUDA, MLP pequena, MLP profunda ou PyTorch.

[![Abrir entrega final no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/main/04_entrega_final_colab.ipynb)

Abra [04_entrega_final_colab.ipynb](../notebooks/etapa4/04_entrega_final_colab.ipynb), use **Executar tudo** e forneça os três arquivos oficiais: `treino.csv`, `teste_sem_rotulo.csv` e `modelo_de_submissao.csv`. A execução padrão usa CPU e gera `submissao_3.csv`. O notebook contém todas as funções e mostra os agregados registrados dos outros modelos, identificados como resultados anteriores. Ative `REFAZER_COMPARACAO=True` e selecione GPU para repetir também os 75 ajustes completos. O [notebook 03](../notebooks/etapa3/03_comparacao_completa_ordem_professora_colab.ipynb) continua dedicado a essa reavaliação, com GPU obrigatória.

A [cópia final executada](../entrega/etapa4/04_entrega_final_colab.ipynb) foi validada localmente: 26 células de código sem erros, 14 fontes idênticas e cinco gráficos. A RF foi treinada novamente pelo notebook e produziu **o mesmo CSV, byte a byte**, da execução modular. A suíte passou em **64 testes**. A instalação e o seletor de arquivos em uma sessão nova na nuvem não foram executados; a validação ocorreu em kernel local com as dependências fixadas.

A submissão local fica em `entrega/etapa4/submissao_3.csv`, com 24.333 IDs na ordem original, e deve ser enviada pela equipe no Canvas. Ela é ignorada pelo Git, assim como bases, modelos serializados e checkpoints. O GitHub publica código, notebooks, gráficos e agregados. As [métricas finais e verificações](../output/etapa4/diagnostico.md) distinguem validação interna das previsões do teste oficial; o gabarito e o ranking ainda não estão disponíveis.

Para reproduzir localmente, com as dependências CPU de `requirements-stage3-report.txt`:

```powershell
python etapa4_final.py --acao explicar --treino data/raw/treino.csv
python etapa4_final.py --acao final --treino data/raw/treino.csv --teste data/raw/teste_sem_rotulo.csv --modelo-submissao data/raw/modelo_de_submissao.csv
python relatar_etapa4.py
```

`python preparar_notebook_etapa4.py` regenera a cópia independente. `python preparar_relatorio_final.py` usa ReportLab/pypdf e os agregados públicos para gerar o PDF. A importância por permutação usa três repetições nos cinco folds de validação, sem o teste oficial, e agrupa dummies por atributo. A importância por impureza segue o material de RF da disciplina.

## Comparação atual — todos os modelos na ordem da professora

O [notebook completo](../notebooks/etapa3/03_comparacao_completa_ordem_professora_colab.ipynb) reúne RF, RF com pesos, SVM linear, SVM RBF em CPU e CUDA, MLP pequena, MLP profunda e rede PyTorch CUDA. São 75 ajustes nas mesmas cinco divisões por grupos, sobre 58.468 registros após deduplicação. Os hiperparâmetros foram fixados antes da execução. A comparação anterior com 69.833 registros continua preservada nas seções históricas abaixo; suas métricas pertencem a outra população.

No Colab, escolha uma **GPU NVIDIA**, envie o notebook, use **Executar tudo** e forneça apenas `treino.csv`. Todas as fontes estão incorporadas. A primeira execução prepara Python 3.12.14 e ambientes separados para CPU, cuML 26.10.0 e PyTorch 2.10.0 em `temp/`. O treino completo pode levar dezenas de minutos ou mais, conforme o hardware. SVM CUDA usa diretamente `cuml.svm.SVC`, sem fallback CPU. As três redes treinam 120 épocas completas por ajuste, com retropropagação e Adam.

A ordem auditada do treino é outliers → imputação → discretização → codificação → normalização → redução de atributos → seleção de instâncias → balanceamento → modelo. A referência usa mediana, ausência categórica explícita, one-hot e Z-score. Outliers, discretização, redução e ENN estão desativados conforme o estudo anterior. A comparação testa sem amostragem e oversampling de razão 0,5, além da RF com pesos sem amostragem.

Na validação há somente transformações com os parâmetros aprendidos no treino, na mesma ordem. Suas linhas, índices e classes permanecem intactos: sem remoção de extremos, seleção de instâncias ou balanceamento. As matrizes de validação são idênticas nas duas versões de amostragem. Cada modelo recebe exatamente o mesmo arquivo numérico da respectiva versão; hashes, grupos e matrizes são conferidos antes da consolidação.

Os [resultados completos](../output/comparacao_completa/diagnostico.md) incluem F1-macro, precisão, recall e F1 por classe, TP/TN/FP/FN, FPR/FNR, especificidade, ROC-AUC, average precision, MCC, acurácia balanceada e concordância CPU/CUDA. São resultados exploratórios de validação interna. O teste oficial não tem rótulos e não é utilizado nesta comparação; a escolha aprovada e o treino para submissão estão descritos na seção de entrega final acima.

A [cópia executada](../entrega/etapa3/03_comparacao_completa_ordem_professora_colab.ipynb) contém as tabelas e figuras. Na validação local de 28/11/2026, os 75 ajustes reais foram concluídos, a auditoria reconstruiu os folds e recalculou as métricas, e os 60 testes então existentes passaram. Em seguida, o notebook executou suas 18 células de código sem erros, retomando esses ajustes conferidos: as 12 fontes incorporadas são idênticas às locais e as três imagens correspondem aos arquivos publicados. O seletor de upload e a instalação em uma sessão nova do Colab não foram executados na nuvem. A RF com oversampling teve a maior média de F1-macro, 0,863593, e foi posteriormente aprovada pela equipe para a etapa final.

Para executar em Linux com GPU e instalar as dependências em ambientes locais isolados:

```bash
python executar_comparacao_completa.py --dados data/raw/treino.csv
```

`NSLKDD_DESTINO` no notebook permite apontar para uma pasta persistente do Drive já montado. Checkpoints, previsões, índices e matrizes por linha ficam em `temp/`, ignorado pelo Git. Dados, fontes e ambiente precisam coincidir para retomar um destino; para outro experimento, use outro diretório. Os ajustes GPU usam um lock compartilhado; não inicie dois orquestradores no mesmo destino.

Para regenerar o notebook após editar as fontes, execute `python preparar_notebook_comparacao_completa.py`. O gerador confere a sintaxe das células e os bytes das fontes incorporadas. A instalação segue os pacotes [oficiais do cuML](https://docs.nvidia.com/cuml/26.10/supported_versions/) e requer [Linux ou WSL2 compatível com CUDA](https://docs.nvidia.com/datascience/install/).

## Base oficial

Coloque os arquivos oficiais do Canvas em `data/raw/`: `treino.csv`, `teste_sem_rotulo.csv` e `modelo_de_submissao.csv`. A pasta e esses nomes de arquivo estão no `.gitignore`; os dados não devem ser versionados. O notebook da Etapa 1 lê apenas `data/raw/treino.csv`, usa `class` como alvo e não depende de Kaggle, internet, `nslkdd.zip`, `KDDTrain+.txt`, `attack_type` ou `difficulty`.

## Executar no Google Colab

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/feat/preprocessamento-etapa2/01_analise_exploratoria_colab.ipynb)

1. Abra a cópia `01_analise_exploratoria_colab.ipynb` pelo botão acima.
2. Escolha **Ambiente de execução > Executar tudo**.
3. Se solicitado, selecione apenas o `treino.csv` oficial. As demais células continuam em sequência.

Essa cópia contém as funções de diagnóstico. Não é necessário clonar o repositório, enviar `preprocessamento.py` ou editar caminhos. O treino já enviado para a pasta inicial da sessão ou para `data/raw/` é reutilizado; caso não exista, o notebook abre o seletor de arquivo. Os CSVs continuam fora do Git e, em uma nova máquina de execução do Colab, precisam ser fornecidos novamente.

Para evitar reinstalações do ambiente durante a execução, a cópia usa as bibliotecas disponíveis e instala apenas as ausentes. Ela mostra as versões utilizadas, que podem diferir das versões fixadas em `requirements.txt` para a validação local. O funcionamento e a duração da máquina do Colab estão descritos no [FAQ oficial](https://research.google.com/colaboratory/faq.html).

O notebook modular `01_analise_exploratoria.ipynb` e `preprocessamento.py` são as fontes de manutenção. Para atualizar a cópia versionada do Colab após editar essas fontes:

```powershell
python preparar_entrega_etapa1.py --colab
```

O comando gera o arquivo sem saídas da base. A análise permanece a mesma; somente a preparação do ambiente e o carregamento do CSV são adaptados.

A cópia foi executada em kernels locais isolados com as bibliotecas de referência e com pandas 2.2.3, NumPy 2.4.6, Matplotlib 3.10.0 e Seaborn 0.13.2, versões da [lista publicada pelo Colab](https://github.com/googlecolab/backend-info/blob/main/pip-freeze.txt) consultada em 01/11/2026. As duas execuções produziram o mesmo diagnóstico e nove gráficos. O seletor do CSV foi simulado na validação local; a sessão em nuvem não foi acessada.

## Executar localmente

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Abra `01_analise_exploratoria.ipynb` a partir da raiz, selecione o Python da `.venv` no ambiente de notebooks e execute as células na ordem. Quem já usa outro ambiente de notebooks pode instalar `requirements.txt` nesse ambiente.

O notebook do Git é mantido sem saídas com registros da base. As cópias executadas ficam em `temp/`, fora do versionamento. O relatório em PDF é versionado em `output/pdf/`.

## Entrega da Etapa 1: relatório em PDF

O arquivo versionado da Etapa 1 é [o resumo em PDF](../output/pdf/etapa1_resumo.pdf), com uma página de achados e limitações. O [notebook da análise](../notebooks/etapa1/01_analise_exploratoria.ipynb) deve ser executado com `preprocessamento.py` na raiz do projeto, seguindo as instruções acima.

A identificação do resumo informa o Trabalho Prático 3 e os cinco integrantes da equipe. Ele não substitui o relatório acadêmico final.

O relatório aponta diretamente para a branch `feat/preprocessamento-etapa2`, que contém a versão revisada da análise. Essa branch ainda não foi integrada à `main`. A equipe autorizou tornar o repositório público para permitir o acesso da professora pelo link. Os CSVs e as cópias executadas locais continuam fora do Git.

## Cópia independente do notebook, opcional

```powershell
python preparar_entrega_etapa1.py
```

O comando gera `temp/entrega-etapa1/01_analise_exploratoria_entrega.ipynb`, `requirements.txt` e `LEIA-ME.md`. As funções atuais de `preprocessamento.py` são incluídas no notebook gerado; quem recebe a entrega não precisa desse módulo nem do repositório. A manutenção continua no notebook original e no módulo, para evitar duas implementações diferentes.

A geração produz uma cópia sem saídas: coloque o `treino.csv` oficial na mesma pasta, abra o notebook nessa pasta, selecione o Python com as bibliotecas indicadas e execute tudo a partir de um kernel reiniciado. Também é possível ajustar `DATA_PATH` para apontar ao treino em outro local. Essa cópia é um apoio para execução fora do repositório; o arquivo da entrega é o PDF. O CSV não é copiado pelo comando nem incluído no pacote de apoio. Os arquivos de teste não são necessários para a Etapa 1.

Requisitos: Python 3.11 ou superior, as versões de `requirements.txt` e um ambiente de notebooks com IPython. O ambiente usado na validação é Python 3.12. A cópia executada do notebook modular fica em `temp/validacao-etapa1-2026-11-01/`; a versão independente para entregar fica em `temp/entrega-etapa1/`.

## Escopo da Etapa 1

O notebook caracteriza base, desbalanceamento, ausências, categorias, duplicatas, conflitos, regras de domínio, `su_attempted`, redundâncias e extremos. Também investiga as relações de todos os atributos com a classe e o padrão de ausência das três colunas sob investigação temporal.

As associações estatísticas são evidências descritivas. A origem e a disponibilidade de `score_ids_legado`, `tipo_alerta_soc` e `tempo_resposta_analista_min` ainda precisam de confirmação para concluir se há vazamento. O notebook separa essas hipóteses dos fatos observados.

As regras de domínio são apresentadas separadamente dos limites indicativos dos contadores. As contagens de duplicatas e conflitos têm definições explícitas e não devem ser somadas. O impacto hipotético da remoção é mostrado por classe.

Nenhum modelo é treinado, nenhuma técnica de balanceamento é aplicada e nenhum registro é removido nesta etapa. A retirada de `num_outbound_cmds` das entradas dos futuros modelos, aprovada em 14/10, permanece documentada; o atributo original é mantido no diagnóstico.

## Registro de decisões

[DECISOES.md](DECISOES.md) reúne as escolhas aprovadas, as regras do enunciado e os pontos que continuam em discussão.

## Etapa 2 — Pré-processamento no Colab

No [Google Colab](https://colab.research.google.com/), use **Arquivo → Fazer upload de notebook** para abrir [02_preprocessamento_colab.ipynb](../notebooks/etapa2/02_preprocessamento_colab.ipynb). Escolha **Ambiente de execução → Executar tudo** e forneça o `treino.csv` oficial do Canvas quando solicitado. A execução instala as bibliotecas necessárias em um ambiente separado quando as versões são diferentes. O notebook inclui todo o código e usa apenas esse CSV. A preparação das dependências e os 137 ajustes levam alguns minutos em CPU.

As tabelas mostram as alternativas de limpeza, imputação, codificação, escala, balanceamento e redução, além das combinações com árvore e rede neural. A validação usa divisões por grupo dentro do treino oficial. Os resultados e as justificativas de cada escolha estão em [DECISOES.md](DECISOES.md).

## Etapa 3 — Experimento inicial com SVM

O [notebook de SVM](../notebooks/etapa3/historico/03_svm_colab.ipynb) compara SVM linear e SVM com kernel RBF usando as divisões por grupo da Etapa 2. Abra no Colab, escolha **Executar tudo** e forneça o `treino.csv` oficial quando solicitado. O código executa em CPU. A variável `TRABALHADORES` permite rodar uma ou duas divisões em paralelo. Na validação local, a busca levou cerca de 11 minutos e a avaliação da quinta divisão levou mais cerca de 2 minutos.

O [notebook de SVM RBF em CPU e CUDA](../notebooks/etapa3/historico/03_svm_cuda_colab.ipynb) compara as tolerâncias `1e-3` e `1e-4` sem teto explícito de iterações. No Colab, selecione uma GPU em **Alterar tipo de ambiente de execução** e depois use **Executar tudo**. O notebook ajusta a SVM RBF com cuML nas quatro primeiras divisões e mede a CPU na primeira delas por padrão. Na sessão sem GPU, a comparação de tolerâncias roda em CPU.

O [notebook de Random Forest](../notebooks/etapa3/historico/03_random_forest_colab.ipynb) usa a mesma preparação e as mesmas divisões da SVM. Compara profundidade e ponderação de classes e apresenta a matriz de confusão e as métricas por classe na quinta divisão. No Colab, use **Executar tudo** e forneça o `treino.csv` oficial quando solicitado.

O [notebook de redes neurais](../notebooks/etapa3/historico/03_redes_neurais_colab.ipynb) compara uma MLP com 16 neurônios em uma camada oculta e uma MLP com três camadas ocultas de 64, 32 e 16 neurônios. Cada rede treina 120 épocas por divisão. A retropropagação calcula os gradientes e o Adam atualiza os pesos. As tabelas incluem as épocas, métricas e matrizes de confusão. O notebook roda em CPU no Colab e pede apenas o `treino.csv` oficial.

O [notebook de deep learning](../notebooks/etapa3/historico/03_deep_learning_colab.ipynb) treina uma candidata em PyTorch com quatro camadas ocultas e dropout. Ele mostra o ciclo de retropropagação e Adam e executa 120 épocas por divisão. No Colab, selecione GPU para usar CUDA ou execute em CPU. O único arquivo de dados necessário é o `treino.csv` oficial.

## Etapa 3 — Comparação reproduzível

As correções de pré-processamento e o protocolo de seleção interna/avaliação externa por grupos estão em `dados_etapa2.py`, `tecnicas_etapa2.py` e `stage3_evaluation.py`. Os notebooks do Colab incorporam cópias geradas dessas fontes e continuam independentes. A quinta divisão histórica já foi consultada no desenvolvimento e não constitui teste intocado.

Use Python 3.12 e `requirements-stage3-report.txt` para executar a comparação completa, gerar gráficos e validar o notebook. Esse arquivo inclui as dependências CPU. PyTorch e cuML são opcionais e ficam fora do orçamento desta comparação.

Abra [03_comparacao_modelos_colab.ipynb](../notebooks/etapa3/historico/03_comparacao_modelos_colab.ipynb) por upload no Colab e execute todas as células. Ele incorpora os módulos necessários, verifica as versões e solicita somente `treino.csv`. São 15 candidatos, cinco divisões externas e duas internas, sem reduzir a base oficial. A comparação e suas limitações estão no notebook e nos [resultados agregados](../output/stage3/resultados.json).

Para executar localmente, com a base em `data/raw/treino.csv`:

```powershell
python -m pip install -r requirements-stage3-report.txt
python stage3_comparison.py
python -m unittest discover -s tests -v
python preparar_notebooks_etapa3.py --check
```

O executor salva cada ajuste em `temp/stage3_runs/comparacao_cpu/`. Repetir o comando retoma os ajustes concluídos quando dados, fontes, versões e configurações coincidem. Para uma experiência diferente, use outro `--destino`. Não rode dois processos no mesmo destino. O notebook aceita `NSLKDD_TREINO` e `NSLKDD_DESTINO` como variáveis de ambiente; no Colab, use uma pasta do Drive já montado para preservar checkpoints entre sessões.

Os [resultados agregados da base oficial](../output/stage3/resultados.json), as [tabelas por divisão](../output/stage3/resultados_por_divisao.csv) e [cinco gráficos](../output/stage3/f1_algoritmos.png) estão versionados. A RF livre com oversampling 0,5 foi o pipeline recomendado, com F1-macro médio de 0,878817 ± 0,005054 em cinco divisões externas. Os índices, rótulos e previsões por linha permanecem fora do Git. Para recalcular tabelas e gráficos sem treinar:

```powershell
python stage3_comparison.py --somente-relatorio
```

A comparação externa contribui para escolher o pipeline final; a pontuação do vencedor não é uma estimativa final independente. O histórico de `DECISOES.md`, incluindo a quinta divisão reutilizada e redes com escolha antiga de épocas, permanece separado dos novos resultados.

## Entrega acadêmica da Etapa 3

O estudo complementar da ordem do pré-processamento está descrito ao final deste documento.

O arquivo para enviar à professora é [entrega/etapa3/03_comparacao_modelos_colab.ipynb](../entrega/etapa3/03_comparacao_modelos_colab.ipynb). Ele contém o mesmo código do notebook fonte, a tabela comparativa e as saídas verificadas das cinco figuras. A pasta de entrega não contém o CSV oficial, documentos internos, logs nem materiais da Etapa 4. A identificação da equipe e a declaração do apoio de IA generativa estão no notebook.

Para reproduzir no Google Colab, faça upload desse único arquivo, escolha **Ambiente de execução → Executar tudo** e selecione apenas o `treino.csv` oficial quando solicitado; nomes de download como `treino (1).csv` também são aceitos. O notebook incorpora os módulos do projeto e instala as versões necessárias em um diretório separado. A execução completa pode demorar e os checkpoints ficam na sessão, a menos que `NSLKDD_DESTINO` seja configurado para uma pasta persistente. A cópia de entrega foi executada em kernel local isolado fora da raiz do repositório, com o CSV oficial e um checkpoint compatível; não houve execução em uma sessão Colab remota.

## Estudo complementar — ordem do pré-processamento da professora

O [novo notebook](../notebooks/etapa3/03_preprocessamento_ordenado_colab.ipynb) compara as etapas na ordem do slide: outliers, imputação, discretização, codificação, normalização, redução de atributos, seleção de instâncias e balanceamento, antes do classificador. Cada etapa registra sua posição, configuração e contagem de classes. `transform()` preserva as linhas da validação; somente o treino recebe remoção de outliers, ENN e balanceamento. As técnicas desativadas também aparecem na auditoria.

A [cópia executada](../entrega/etapa3/03_preprocessamento_ordenado_colab.ipynb) contém as duas tabelas, duas figuras e o diagnóstico. As 12 células de código foram executadas em kernel local com as dependências fixadas e os checkpoints verificados; o CSV oficial continua fora da entrega. A suíte completa de 49 testes e a verificação de sincronização dos notebooks passaram.

São 105 ajustes com parâmetros fixados antes dos resultados: dois controles no protocolo histórico (69.833 linhas) e 19 candidatas no protocolo com deduplicação antes dos folds (58.468 linhas), cada uma em cinco divisões por grupos. As duas populações têm folds diferentes; as diferenças pareadas são calculadas somente entre candidatas da mesma população e família. Não se trata de uma nova avaliação independente ou de busca exaustiva de combinações.

Os experimentos comparam ausência de remoção de outliers, Z-score e IQR; discretização uniforme e por quantis; one-hot e códigos inteiros; quatro escalas; PCA e filtro ANOVA; ENN; e duas técnicas de balanceamento. A RF mantém os parâmetros da referência anterior. As quatro candidatas de escala da MLP pequena cumprem 120 épocas. A candidata `rf_todas_etapas` ativa conjuntamente as oito etapas. Os [resultados e a discussão](../output/preprocessamento_ordenado/diagnostico.md) indicam os efeitos, inclusive a perda de anomalias causada pelos filtros.

Para reproduzir, use somente o `treino.csv` oficial:

```powershell
python -m pip install -r requirements-stage3-report.txt
python -m unittest -v tests.test_preprocessamento_ordenado
python comparar_preprocessamento_ordenado.py --dados data/raw/treino.csv
python relatar_preprocessamento_ordenado.py
```

Na validação local em Windows, a suíte completa foi executada com `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` e `MKL_NUM_THREADS=1`. No PowerShell, defina essas variáveis com `$env:NOME='1'` antes de iniciar o Python. Isso mantém a configuração de uma thread numérica por processo usada nos ajustes e evita excesso de threads ao paralelizar folds. O notebook já configura essas variáveis para o executor dos experimentos.

Os checkpoints em `temp/estudo_ordem/` permitem retomar os ajustes quando código, dados, ambiente e plano coincidem. As tabelas e figuras agregadas ficam em `output/preprocessamento_ordenado/`; previsões e índices por linha permanecem fora do Git. `preparar_notebook_preprocessamento.py` gera a cópia independente do notebook. O estudo preserva os resultados anteriores e fornece evidências para discutir a escolha do pipeline final.

## Diagnóstico das divisões com silhueta

O [diagnóstico por silhueta](../output/diagnostico_divisoes/diagnostico.md) usa como dois rótulos a **origem treino** e a **origem validação interna**. Ele não executa K-means nem interpreta essas origens como as classes normal/anomaly. Usa os mesmos cinco folds por grupos do estudo deduplicado e compara referência, PCA e ANOVA, sempre com transformações ajustadas somente no treino e antes do balanceamento.

Uma silhueta alta por origem sinaliza separação geométrica entre os conjuntos; não é uma nota alta para a divisão. Valores próximos de zero são compatíveis com sobreposição, sem comprovar equivalência de distribuição, ausência de vazamento ou qualidade da classificação. A seleção de atributos é aprendida no treino e aplicada aos demais conjuntos; o teste oficial não participa dessa escolha. O F1-macro de validação permanece o critério principal.

```powershell
python -m unittest -v tests.test_diagnostico_silhueta
python diagnostico_divisoes_silhueta.py --dados data/raw/treino.csv
```

O diagnóstico usa 500 pontos por origem, três amostragens e 20 embaralhamentos de referência por amostra. As proporções de normal/anomaly são preservadas aproximadamente dentro de cada origem. As amostras/folds se sobrepõem; os desvios são descritivos e não são intervalos de confiança. Nenhuma divisão ou configuração é alterada em função da silhueta.
