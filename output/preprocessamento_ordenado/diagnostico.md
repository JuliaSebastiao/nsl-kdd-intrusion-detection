# Comparacao do pre-processamento na ordem da professora

Estudo exploratorio complementar a Etapa 3; os resultados historicos foram preservados.

## Protocolo e populacoes

Nao foi utilizado o teste oficial sem rotulos. Todos os candidatos de cada protocolo usam os mesmos cinco folds de StratifiedGroupKFold, semente 42. Grupos com entradas C iguais permanecem juntos. Os parametros dos candidatos foram definidos antes dos resultados; nao ha busca adaptativa ou selecao interna neste estudo de tecnicas fixas.

Na execucao local, folds independentes foram calculados em processos separados, com uma thread numerica por processo e checkpoints isolados. Os tempos sao informativos e variam com a carga da maquina; nao foram usados para selecionar tecnicas.

- **historico**: 69,833 registros; classes {'normal': 65754, 'anomaly': 4079}. Mantem a populacao anterior, remove duplicatas somente do ajuste de cada fold.
- **slide**: 58,468 registros; classes {'normal': 54949, 'anomaly': 3519}. Remove duplicatas de entradas C corrigidas + classe antes dos folds, como no slide. Preserva duas linhas de mesmo grupo quando os rotulos sao opostos.

As populacoes e os folds desses dois protocolos diferem. Suas medias nao devem ser subtraidas como se fossem resultados pareados. Cada variante abaixo e comparada com a referencia da mesma familia, na mesma populacao e nos mesmos folds.

## Ordem e escolhas fixadas

Limpeza deterministica e deduplicacao -> folds -> outliers -> imputacao -> discretizacao -> codificacao -> normalizacao -> reducao de atributos -> selecao de instancias -> balanceamento -> classificador. Etapas desativadas sao registradas explicitamente.

- Outliers: nenhum, Z-score com limite 3, ou IQR com multiplicador 1,5, antes da imputacao. Limites calculados somente no treino. As sete medidas avaliadas sao duration, src_bytes, dst_bytes, count, srv_count, dst_host_count e dst_host_srv_count. Flags e taxas nao foram incluidos nesse filtro. IQR zero segue a formula, sem mudar o limiar depois dos resultados.
- Imputacao: mediana para numericos e categoria explicita para ausencias nominais. As estrategias de imputacao ja comparadas na Etapa 2 nao foram repetidas aqui.
- Discretizacao: cinco intervalos de largura igual ou por quantis nas mesmas sete medidas. Os intervalos sao codificados como categorias; nao como distancias entre numeros de bins.
- Codificacao: one-hot ou codigos inteiros, com tratamento de categorias desconhecidas.
- Escala: Z-score, Min-Max, RobustScaler ou nenhuma; ajuste exclusivamente no treino, somente nos numericos que nao foram discretizados.
- Reducao: nenhuma, PCA de ate 60 componentes ou filtro ANOVA de ate 60 atributos. PCA/filtro aprendem somente no treino, antes de ENN e balanceamento.
- Instancias: nenhuma ou ENN com tres vizinhos, removendo somente da classe majoritaria. CNN nao faz parte deste plano; ENN e a tecnica de selecao de instancias testada.
- Balanceamento: nenhum, oversampling ou undersampling aleatorios, razao anomaly/normal de 0,5. So o treino recebe fit_resample. Outliers/ENN nao removem linhas da validacao.
- RF: 100 arvores, profundidade livre, min_samples_leaf=2, max_features=sqrt, sem pesos. Rede pequena: 16 neuronios ocultos, ReLU, retropropagacao e Adam, 120 epocas completas.

A candidata rf_todas_etapas ativa Z-score para outliers, discretizacao por quantis, one-hot, padronizacao, PCA, ENN e oversampling, na ordem do slide. Os demais testes alteram um fator por vez em relacao a referencia de sua familia.

## Comparacoes na populacao do slide

Precisao e recall abaixo referem-se a anomaly. Desvio entre folds nao e intervalo de confianca. A diferenca pareada e calculada fold a fold.

| Candidata | F1-macro medio | Desvio | Precisao anomaly | Recall anomaly | Delta de F1 | Folds melhores |
|---|---:|---:|---:|---:|---:|---:|
| rf_referencia | 0.863593 | 0.005100 | 71.8018% | 77.2550% | +0.000000 | 0/5 |
| rf_minmax | 0.863589 | 0.004960 | 71.8011% | 77.2550% | -0.000004 | 1/5 |
| rf_sem_escala | 0.863531 | 0.004912 | 71.7809% | 77.2550% | -0.000061 | 1/5 |
| rf_escala_robusta | 0.863391 | 0.005022 | 71.7554% | 77.2280% | -0.000201 | 0/5 |
| rf_outliers_z3 | 0.863163 | 0.004639 | 71.6788% | 77.2326% | -0.000430 | 2/5 |
| rf_codigos_inteiros | 0.863107 | 0.005948 | 71.7990% | 77.0610% | -0.000485 | 2/5 |
| rf_enn3 | 0.860703 | 0.004538 | 70.2693% | 77.9624% | -0.002890 | 0/5 |
| rf_intervalos_quantis | 0.858538 | 0.005863 | 70.6641% | 76.5443% | -0.005055 | 0/5 |
| rf_intervalos_uniformes | 0.853577 | 0.004918 | 69.8408% | 75.4935% | -0.010016 | 0/5 |
| rf_subamostragem | 0.851022 | 0.004284 | 67.1770% | 77.9075% | -0.012571 | 0/5 |
| rf_sem_balanceamento | 0.848202 | 0.008185 | 73.3339% | 69.6391% | -0.015391 | 0/5 |
| rf_pca60 | 0.842978 | 0.005574 | 68.0791% | 73.2510% | -0.020615 | 0/5 |
| rf_filtro60 | 0.838821 | 0.006366 | 66.7152% | 73.1873% | -0.024772 | 0/5 |
| mlp_zscore | 0.833964 | 0.006049 | 63.3275% | 75.7759% | +0.000000 | 0/5 |
| mlp_minmax | 0.832218 | 0.004129 | 63.1096% | 75.2823% | -0.001747 | 2/5 |
| rf_outliers_iqr | 0.824471 | 0.007266 | 63.5120% | 71.2377% | -0.039122 | 0/5 |
| rf_todas_etapas | 0.819205 | 0.006421 | 59.3915% | 75.0615% | -0.044387 | 0/5 |
| mlp_robusta | 0.807185 | 0.019894 | 57.5063% | 72.7911% | -0.026779 | 0/5 |
| mlp_nenhuma | 0.735592 | 0.048575 | 41.5074% | 71.2596% | -0.098372 | 0/5 |

## Retirada de linhas e risco de apagar intrusoes

As contagens abaixo somam os cinco treinos, que se sobrepoem. Nao representam instancias unicas da base. A classe foi usada somente para auditar a retirada; os limites de outliers nao usam os rotulos.

| Candidata | Etapa | Linhas retiradas nos treinos | Anomalias retiradas nos treinos |
|---|---|---:|---:|
| rf_outliers_z3 | outliers | 1739 | 167 |
| rf_outliers_iqr | outliers | 104536 | 9821 |
| rf_enn3 | selecao_instancias | 13748 | 0 |
| rf_todas_etapas | outliers | 1739 | 167 |
| rf_todas_etapas | selecao_instancias | 13187 | 0 |

## Leitura dos resultados e limites

Nesta populacao e nestes folds, a RF com maior media foi **rf_referencia**, F1-macro **0.863593 +/- 0.005100**. A maior media entre as quatro escalas da rede foi **mlp_zscore**.

A maior media nao prova superioridade estatistica nem autoriza trocar automaticamente o pipeline final. Os folds ja foram consultados historicamente; a escolha baseada neste estudo deve ser descrita como exploratoria. A avaliacao final independente permanece com o gabarito do teste oficial, que nao foi utilizado.

A ordem do slide define dependencias e isolamento. Nao exige apagar todo valor extremo ou manter todas as tecnicas ativas. A candidata com todas as etapas testa o efeito conjunto; a decisao deve considerar F1, recall, falsos positivos/negativos e perda de anomalias, preservando as comparacoes que pioram o resultado.

As tabelas por divisao incluem TP, TN, FP, FN e duracoes. resultados.json guarda o hash da base, fontes, configuracoes, avisos e auditoria de cada etapa. Predicoes, rotulos e indices por linha ficam somente nos checkpoints ignorados em temp/.
