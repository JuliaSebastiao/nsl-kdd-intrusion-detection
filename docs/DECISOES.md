# Decisões do projeto

Este registro separa escolhas aprovadas, regras do enunciado e questões ainda abertas. Os diagnósticos são reproduzidos no notebook.

## Escolhas aprovadas

| Data | Decisão | Justificativa e alcance |
| --- | --- | --- |
| 13/10/2026 | Manter o repositório privado nesta fase | A mudança para público será feita em uma etapa futura, ainda sem data definida. |
| 13/10/2026 | Comparar manter os registros com retirar grupos conflitantes | A comparação é um experimento futuro, aplicado somente ao treino de cada rodada. Não foi aprovada uma exclusão definitiva de todos os conflitos. |
| 14/10/2026 | Retirar `num_outbound_cmds` das entradas dos futuros modelos | Era zero em todo o treino original e continua constante na base oficial nova. A coluna permanece na base original e no diagnóstico. |
| 01/11/2026 | Integrar `feat/eda-data-quality` à `main` | Reaproveitar os cinco commits da equipe que adaptam a primeira entrega à base oficial, preservando o histórico e a autoria. |
| 01/11/2026 | Manter os CSVs em `data/raw/`, fora do versionamento | A pasta e os nomes dos três arquivos oficiais são ignorados pelo Git, inclusive se forem copiados para a raiz por engano. |
| 01/11/2026 | Completar o diagnóstico antes de escolher tratamentos | A etapa 1 investiga dados, relações com a classe e possíveis vazamentos. Não aplica imputação, balanceamento, remoção de registros ou treinamento de modelos. |
| 01/11/2026 | Deixar `tempo_resposta_analista_min` fora dos experimentos por enquanto | Decisão provisória, assumindo que é o tempo observado de resposta do analista à conexão avaliada, posterior ao momento da detecção. Manter na base original e no diagnóstico. Reavaliar se a origem confirmar que é uma estimativa ou estatística histórica disponível antes da classificação. |
| 01/11/2026 | Deixar `tipo_alerta_soc` fora dos experimentos por enquanto | Decisão provisória, pois não foi esclarecido se o alerta é anterior à classificação ou resultado de investigação posterior. A associação com a classe não comprova vazamento. Manter a coluna original e reavaliar se sua disponibilidade anterior for confirmada. |
| 01/11/2026 | Deixar `score_ids_legado` fora da referência inicial por enquanto | Decisão provisória até confirmar como o escore foi produzido, com quais dados e se está disponível antes da classificação. Um detector anterior independente pode fornecer uma entrada legítima; a associação observada não comprova vazamento. Manter a coluna original para diagnóstico e reavaliação. |
| 01/11/2026 | Comparar três representações das colunas derivadas | A: manter as cinco derivadas (45 atributos candidatos); B: retirar `src_bytes_kb`, `dst_bytes_kb`, `same_srv_pct` e `protocolo_cod`, mantendo `total_bytes` (41); C: retirar as cinco derivadas (40). Contagens após as quatro exclusões aprovadas e antes da codificação. A comparação será interna ao treino, sem escolher antecipadamente uma versão vencedora ou alterar a base original. |
| 01/11/2026 | Preparar uma cópia independente com as funções dentro do notebook | Atender ao fechamento da Etapa 1 com diagnóstico breve revisado e cópia executada reproduzível, sem exigir o módulo local de quem recebe. Gerar a cópia a partir do notebook e de `preprocessamento.py`, preservados como fontes de manutenção. Manter as cópias executadas em `temp/`, fora do Git, e não incluir os CSVs. Essa cópia é um apoio; a entrega é o relatório em PDF, conforme a confirmação posterior da equipe. |
| 01/11/2026 | Entregar um relatório em PDF com o link do notebook no GitHub | Formato confirmado pela usuária para esta primeira etapa. Versionar o relatório em `output/pdf/`, com identificação do grupo Trabalho prático 3, achados, limites das conclusões, orientações de reprodução e o link direto para o notebook revisado na branch `feat/preprocessamento-etapa2`. |
| 01/11/2026 | Tornar o repositório público | Mudança expressamente autorizada pela usuária para permitir o acesso da professora ao link do relatório. Substitui a preferência inicial por privacidade. Os CSVs e os arquivos temporários continuam ignorados. |
| 01/11/2026 | Adaptar o relatório ao padrão ABNT do guia da PUC Minas | Formatação solicitada pela usuária, que confirmou instituição PUC Minas, curso Ciência da Computação e cidade Belo Horizonte. Aplicar A4, margens superior/esquerda de 3 cm e inferior/direita de 2 cm, Arial 12, entrelinhas 1,5 no corpo, recuo de parágrafo de 1,25 cm, elementos de identificação, sumário, paginação, fontes de tabelas e figura, citações e referências, conforme o guia institucional de 2025. Preservar os achados e o link do notebook. |
| 01/11/2026 | Disponibilizar uma cópia que executa diretamente no Colab | Atender ao pedido de rodar a análise sem clonagem ou configuração manual. Gerar `01_analise_exploratoria_colab.ipynb` com todas as funções incluídas, preparação das bibliotecas e seleção do treino apenas quando ele estiver ausente. Reutilizar bibliotecas do ambiente e exibir suas versões, instalando somente as ausentes, para evitar substituir pacotes já carregados. Manter o ambiente local fixado como referência. A base não será publicada; o envio do CSV continua necessário quando não houver cópia na sessão. As nove células de análise após o carregamento são preservadas. |

## Regras do enunciado atualizado

- Usar os arquivos oficiais disponibilizados pela professora.
- Alvo: `class`, com os valores `normal` e `anomaly`.
- Selecionar modelos e ajustar o pré-processamento usando somente o treino, por validação interna.
- Preservar o teste para gerar a previsão após definir o pipeline final. O gabarito não é divulgado às equipes.
- A submissão final tem `id` e `class_prevista`, preserva os IDs e sua ordem e deve ser reproduzível pelo notebook.
- A métrica oficial é F1-macro, calculada pela professora sobre o teste.
- Na Etapa 1 (01/11), identificar e diagnosticar os atributos categóricos. Na Etapa 2 (07/11), implementar e justificar pelo menos uma técnica de conversão simbólico-numérica, discutindo o efeito da cardinalidade de `service`.

Essas regras são requisitos da atividade, não escolhas entre os cenários antigos de classes.

## O que mudou com a nova base

O treino oficial tem 69.833 registros, 49 atributos e o alvo binário. A descrição geral menciona 41 atributos, mas o CSV inclui oito adicionais e não contém `difficulty`. A leitura deve respeitar o cabeçalho fornecido.

O impacto da retirada dos conflitos aumentou: os grupos conflitantes envolvem 46,482% dos registros `anomaly`. Por isso, preservar a comparação aprovada não significa adotar automaticamente essa limpeza. O efeito deve ser avaliado por classe.

As quatro relações algébricas e a codificação de protocolo são diagnosticadas como redundâncias. O diagnóstico e a base original preservam as colunas derivadas. As versões A, B e C foram comparadas na Etapa 2.

## Entradas nominais

O diagnóstico preserva `protocol_type`, `service` e `flag` como categorias sem ordem. `protocolo_cod` também é nominal, apesar do armazenamento numérico: a associação com a classe já é calculada por V de Cramér, sem interpretar seus códigos como grandezas. `tipo_alerta_soc` continua no diagnóstico categórico, mas está provisoriamente excluída dos experimentos. A identificação por dtype descreve o armazenamento, não substitui essa interpretação semântica.

Na Etapa 1, a detecção de variantes usa `strip` e `casefold` em séries temporárias. Na Etapa 2, a mesma padronização é aplicada nas cópias usadas pelos experimentos. O vocabulário de cada codificador é aprendido na parte de treino de cada divisão. Na validação, o one-hot completo representa categorias novas com zeros nas colunas daquele atributo. O codificador inteiro usa um código reservado para elas. Na versão A, `protocolo_cod` é tratado como nominal.

Referências de implementação — [codificação de categorias](https://scikit-learn.org/stable/modules/preprocessing.html#encoding-categorical-features), [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html) e [prevenção de vazamento](https://scikit-learn.org/stable/common_pitfalls.html).

## Comparação de pré-processamento da Etapa 2

Os experimentos usaram somente o `treino.csv` oficial, com F1-macro como critério principal e recall de `anomaly` como complemento. As opções seguem as Partes 1, 2, 3, 4, 6 e 7 do material da disciplina. A referência foi a versão C, com mediana, categoria explícita para ausência, one-hot completo, Z-score, todas as linhas, sem balanceamento e sem redução. O diagnóstico de domínio serviu para marcar como ausentes durações e bytes negativos e taxas fora de [0, 1] nas cópias de trabalho.

Usamos cinco divisões estratificadas por grupo com semente 42. Os grupos correspondem a entradas iguais na versão C depois da padronização de categorias e das regras de domínio, ignorando o rótulo. As quatro primeiras divisões serviram para a comparação de alternativas. A quinta ficou fora dos ajustes e das medições dessas rodadas e foi usada para conferir as combinações predefinidas. Tinha 13.883 registros, dos quais 788 eram anomalias. A mesma divisão já havia entrado nas médias do piloto anterior. A validação manteve a composição original de cada divisão. Imputação, codificação, escala, seleção e amostragem foram ajustadas apenas nas respectivas parcelas de treino.

### Efeito de variar uma técnica

| Decisão | F1-macro médio nas quatro divisões | Interpretação |
| --- | --- | --- |
| Representação | A 0,8544 · B 0,8544 · C 0,8543 | Usar C, com 40 atributos antes da codificação. As derivadas não trouxeram ganho relevante na árvore de referência. |
| Linhas de treino | Todas 0,8543 · sem duplicatas de mesmo rótulo 0,8556 · sem conflitos 0,8514 · sem ambos 0,8519 | Remover apenas duplicatas de mesmo rótulo nas duas combinações recomendadas. Esse tratamento reduziu cerca de 16% das linhas de ajuste, enquanto excluir conflitos reduziu o recall de anomalias de 70,64% para 69,13% na comparação isolada. |
| Imputação numérica | Mediana 0,8543 · média 0,8553 · mediana com indicador 0,8541 · KNN 0,8570 | O KNN com cinco vizinhos e 2.000 referências amostradas do treino ficou à frente na árvore em quatro de quatro divisões. A mediana fica na referência e na configuração indicada para a rede. |
| Ausência nominal | Categoria explícita 0,8543 · moda 0,8568 | A moda ganhou pouco na árvore. A categoria explícita preserva a informação de que o valor estava ausente e fica na configuração da rede. |
| Codificação | One-hot 0,8543 · one-hot agrupando serviços raros 0,8543 · inteiros 0,8579 | Códigos inteiros ficaram à frente na árvore, mas a combinação com KNN e moda perdeu desempenho na rede. O agrupamento reduziu colunas, com perda de desempenho na divisão reservada da árvore. O one-hot completo continua a referência sem ordem artificial. |
| Escala na rede | Z-score 0,8386 · Min-Max 0,8353 · robusta 0,8000 · sem escala 0,7547 | Usar Z-score. Ele ganhou nas quatro divisões do teste de escala. A rede foi pequena, com 16 neurônios e limite de 16 iterações, atingido nesses testes. |
| Balanceamento na árvore | Nenhum 0,8543 · oversampling 0,8499 · undersampling 0,8261 | Manter a árvore sem amostragem. Os dois métodos usaram a proporção de 1 anomalia para 2 registros normais. O oversampling elevou o recall de 70,64% para 78,81%, com menor precisão de anomalias. |
| Redução na árvore | Nenhuma 0,8543 · filtro univariado de 60 entradas 0,8359 · PCA de 60 componentes 0,8533 | O PCA é a melhor redução entre as duas testadas. Para maximizar F1-macro, manter as entradas das configurações recomendadas. Na árvore com deduplicação, o PCA ficou ligeiramente à frente na divisão reservada, mas abaixo na média das quatro divisões iniciais. |

### Combinações recomendadas para reavaliar na Etapa 3

As duas combinações abaixo usam a versão C, marcam os valores incompatíveis com o domínio como ausentes, removem duplicatas de mesmo rótulo somente durante o ajuste e preservam os grupos conflitantes. Ambas foram testadas com Z-score e sem uma etapa adicional de redução.

| Modelo | Configuração com melhor F1-macro entre as combinações avaliadas para o modelo | Média das quatro divisões | Divisão reservada |
| --- | --- | --- | --- |
| Árvore de decisão, profundidade máxima 8 | KNN numérico, moda para ausências nominais, códigos inteiros e sem balanceamento | F1-macro 0,8592 · recall 72,10% | F1-macro 0,8624 · recall 72,84% |
| Rede neural com 16 neurônios | Mediana, ausência nominal explícita, one-hot completo e oversampling aleatório | F1-macro 0,8430 · recall 76,43% | F1-macro 0,8502 · recall 79,44% |

A árvore com KNN, moda e códigos inteiros superou a referência em todas as quatro comparações e na divisão reservada. A mesma combinação teve F1-macro de 0,8116 na rede nas quatro divisões. O oversampling elevou o recall da rede em relação à configuração deduplicada sem balanceamento, mas a vantagem em F1-macro variou entre divisões. A escolha final deve ser reavaliada com os classificadores da Etapa 3. O teste oficial fica reservado para as previsões finais.

O [notebook independente da Etapa 2](../notebooks/etapa2/02_preprocessamento_colab.ipynb) reproduz as tabelas com o `treino.csv` oficial e grava os resultados por divisão durante a execução. Os resultados anteriores e o roteiro de comparação também estão em `temp/etapa2-comparacao/`, na cópia local. O ambiente utilizado tinha Python 3.12.14, pandas 3.0.1, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.7.2 e imbalanced-learn 0.14.1.

## Etapa 3 — avaliação inicial da SVM

A SVM é candidata a terceiro algoritmo porque o notebook de Bagging da disciplina usa `SVC` como classificador base. A comparação inicial de SVM linear e RBF mantém a mesma preparação em todas as opções. Usamos a versão C, deduplicação de mesmo rótulo no ajuste, mediana, categoria explícita de ausência, one-hot completo e Z-score numérico. Comparamos diferentes valores de C e o efeito de pesar as classes. A escolha da configuração usa F1-macro nas quatro primeiras divisões. A quinta fica separada dessa busca.

O [notebook de SVM](../notebooks/etapa3/historico/03_svm_colab.ipynb) roda em CPU e permite executar duas divisões em paralelo com joblib. A alternativa com CUDA envolve um ambiente NVIDIA compatível e uma comparação à parte com cuML.

Entre as sete opções, o RBF com C igual a 10, gamma definido pela escala e sem pesos de classe foi a melhor SVM pelo F1-macro. Obteve média de 0,8506 nas quatro divisões e 0,8659 na quinta. A melhor linear, com C igual a 0,1, obteve 0,8013 e 0,8168. Aplicar pesos ao RBF com C igual a 10 elevou o recall médio de `anomaly` de 68,23% para 78,10%, mas reduziu o F1-macro médio para 0,8333.

O ajuste mediano por divisão foi de 41,9 segundos no RBF escolhido e 3,7 segundos na melhor linear. A busca completa em CPU levou 11,4 minutos com duas divisões em paralelo, antes da avaliação na quinta divisão.

Na avaliação pós-treino da SVM RBF, a quinta divisão tinha 13.883 registros, dos quais 788 eram anomalias. Das 788 anomalias, 570 foram detectadas e 218 passaram como normais. Entre os 13.095 registros normais, 169 foram classificados como anomalias. O recall de `anomaly` foi 72,34% e a precisão, 77,13%. O notebook da SVM apresenta a matriz e as métricas por classe. Essa é uma avaliação interna com rótulos conhecidos. As métricas do teste oficial dependem do gabarito da professora.

O [experimento CPU/CUDA](../notebooks/etapa3/historico/03_svm_cuda_colab.ipynb) mantém o RBF com C igual a 10 e compara duas tolerâncias sem teto explícito de iterações. Na primeira divisão em CPU, a tolerância de 0,001 convergiu em 54.833 iterações e a de 0,0001 em 138.130. As 13.947 previsões foram idênticas, com F1-macro de 0,8465 nas duas execuções. Mantemos 0,001 como referência. A comparação em CUDA está preparada para Colab com GPU. Os tempos e resultados do cuML ainda precisam ser medidos em uma sessão compatível.

## Etapa 3 — comparação com Random Forest

A comparação planejada reúne quatro configurações de três famílias de classificadores. As configurações são SVM RBF, Random Forest, uma rede neural pequena e uma rede neural mais profunda. A árvore individual serviu como referência na Etapa 2. Para medir a diferença entre algoritmos, o [experimento do Random Forest](../notebooks/etapa3/historico/03_random_forest_colab.ipynb) usa a mesma versão C e a mesma preparação da SVM. O modelo segue o índice de Gini e a semente do exemplo da disciplina. Comparamos profundidade 12 e profundidade livre, ambas com e sem ponderação de classes, em florestas de 100 árvores.

O Random Forest com profundidade livre e ponderação por amostra de cada árvore obteve o maior F1-macro médio, 0,8744, nas quatro divisões de comparação. A mesma configuração sem ponderação obteve 0,8596. A floresta selecionada alcançou F1-macro de 0,8818 na quinta divisão, recall de 80,20% e precisão de 75,42% em `anomaly`. Detectou 632 das 788 anomalias, com 206 falsos alarmes. Na mesma divisão, a SVM detectou 570 anomalias, com 169 falsos alarmes.

## Etapa 3 — comparação inicial das redes com escolha de épocas

Na comparação inicial, usamos uma MLP pequena, com 16 neurônios em uma camada oculta, e uma MLP profunda, com camadas de 64, 32 e 16 neurônios. Para as duas usamos a mesma configuração de treino, semente, preparação e oversampling de uma anomalia para dois registros normais. O número de épocas foi escolhido pelo F1-macro em uma validação agrupada dentro do treino de cada rodada. A quinta divisão usou a mediana arredondada das épocas escolhidas nas quatro rodadas, 30 para a pequena e 18 para a profunda.

| Modelo | F1-macro médio nas quatro divisões | F1-macro na quinta divisão | Recall de anomaly na quinta | Precisão de anomaly na quinta |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0,8744 | 0,8818 | 80,20% | 75,42% |
| SVM RBF | 0,8506 | 0,8659 | 72,34% | 77,13% |
| Rede pequena | 0,8474 | 0,8535 | 80,33% | 66,14% |
| Rede profunda | 0,8420 | 0,8519 | 80,08% | 65,80% |

A rede pequena teve F1-macro maior em três das quatro rodadas e na quinta divisão. Na quinta, usou 1.921 parâmetros, contra 10.241 da profunda. O Random Forest teve o melhor F1-macro da comparação. Detectou 632 anomalias e gerou 206 falsos alarmes na quinta divisão. A rede pequena detectou 633 anomalias e gerou 324 falsos alarmes. A comparação entre famílias mede os pipelines inteiros nas mesmas divisões, pois o oversampling foi usado nas redes. As métricas vieram da validação interna do treino oficial.

## Etapa 3 — redes neurais com 120 épocas fixas

O [notebook atualizado](../notebooks/etapa3/historico/03_redes_neurais_colab.ipynb) treina as duas redes por 120 épocas completas em cada uma das cinco divisões, sem parada antecipada. Usamos as mesmas arquiteturas, os mesmos dados de ajuste e a mesma preparação da comparação inicial. Em cada lote, a retropropagação calcula os gradientes da perda e o Adam atualiza os pesos. A avaliação de F1-macro ocorre depois da última época.

| Rede | F1-macro médio anterior | F1-macro médio com 120 épocas | F1-macro anterior na quinta divisão | F1-macro com 120 épocas na quinta divisão | Recall de anomaly com 120 épocas na quinta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pequena | 0,8474 | 0,8468 | 0,8535 | 0,8512 | 79,70% |
| Profunda | 0,8420 | 0,8441 | 0,8519 | 0,8495 | 78,55% |

A rede profunda ganhou 0,0021 na média das quatro rodadas, enquanto a rede pequena recuou 0,0006. Na quinta divisão, ambas ficaram cerca de 0,0024 abaixo do treino anterior. A rede pequena manteve o maior F1-macro entre as duas arquiteturas. O Random Forest continua com o maior F1-macro médio entre os modelos avaliados, 0,8744.

## Etapa 3 — rede mais profunda com PyTorch

O [notebook de deep learning](../notebooks/etapa3/historico/03_deep_learning_colab.ipynb) avalia uma candidata com quatro camadas ocultas de 128, 64, 32 e 16 neurônios. Usamos ReLU, dropout de 15% após as três primeiras camadas, entropia cruzada binária e Adam. A chamada `perda.backward()` calcula os gradientes e `adam.step()` atualiza os parâmetros. Mantivemos o pré-processamento das MLPs, o oversampling, as divisões e 120 épocas por ajuste. O notebook RNA da disciplina e os slides de retropropagação serviram de referência. A comparação mede configurações completas, pois a arquitetura, a regularização e a implementação variam.

| Rede com 120 épocas | F1-macro médio nas quatro divisões | F1-macro na quinta | Recall de anomaly na quinta | Precisão de anomaly na quinta |
| --- | ---: | ---: | ---: | ---: |
| Pequena em scikit-learn | 0,8468 | 0,8512 | 79,70% | 65,83% |
| Profunda em scikit-learn | 0,8441 | 0,8495 | 78,55% | 66,06% |
| Profunda em PyTorch | 0,8514 | 0,8495 | 79,82% | 65,25% |

A versão PyTorch ficou acima da profunda anterior nas quatro rodadas iniciais. Na quinta, detectou 629 de 788 anomalias e gerou 335 falsos alarmes. Em relação à profunda anterior, foram dez anomalias detectadas a mais e 17 falsos alarmes a mais, com F1-macro praticamente igual. Ela é a candidata para representar a rede profunda na tabela pelo F1-macro médio. O Random Forest segue na frente, com 0,8744 de média e 0,8818 na quinta divisão. O notebook foi validado com PyTorch 2.10.0 e CUDA 12.6 na RTX 2050. Em CPU, foi conferido o funcionamento com uma amostra de duas épocas.

## Questões ainda abertas

- Confirmar a origem e a disponibilidade temporal de `score_ids_legado`, `tipo_alerta_soc` e `tempo_resposta_analista_min`. As três foram excluídas provisoriamente da referência inicial, com possibilidade de reavaliação se sua disponibilidade e origem forem esclarecidas. Associação com a classe é evidência descritiva, não prova de vazamento.
- Verificar `su_attempted = 2` e os valores extremos. Os experimentos preservaram essas observações.
- Reavaliar as combinações recomendadas ao comparar os classificadores da Etapa 3 e definir o pipeline final.

## Critério de interpretação

Valores negativos de duração/bytes e frações fora de [0, 1] são apresentados separadamente de limites indicativos dos contadores. Sem documentação que estabeleça um máximo obrigatório, exceder um limite de referência não comprova erro. O diagnóstico da Etapa 1 preserva a base original.

## Estudo complementar — ordem das etapas, 26/11/2026

A equipe solicitou comparar as etapas de pré-processamento na ordem do slide da professora, antes do classificador. Criamos um fluxo complementar com oito etapas explícitas e auditadas: outliers, imputação, discretização, codificação, normalização, redução de atributos, seleção de instâncias e balanceamento. O treinamento só ocorre após essa sequência. Imputadores, limites de outliers, intervalos, categorias, escalas e projeções são ajustados no treino de cada fold. Na validação são usados os mesmos parâmetros, sem remover linhas, selecionar instâncias ou balancear.

Os parâmetros experimentais foram fixados antes da execução: Z-score com limiar 3, IQR com fator 1,5, discretização uniforme ou por quantis em cinco intervalos, ENN com três vizinhos na classe majoritária e PCA/ANOVA com até 60 atributos. As medidas investigadas para outliers e discretização são duração, bytes de origem/destino e as contagens `count`, `srv_count`, `dst_host_count` e `dst_host_srv_count`; não removemos extremos de flags binários ou taxas limitadas a [0, 1] por esses critérios. São escolhas de teste, ainda não decisões de adoção no pipeline final.

Mantivemos o controle histórico com as 69.833 linhas e deduplicação apenas no treino de cada fold. O protocolo do slide deduplica entradas C já corrigidas mais a classe antes dos folds: restam 58.468 linhas, 54.949 normais e 3.519 anomalias. Grupos com rótulos opostos são preservados. As métricas das duas populações não são comparações pareadas; cada candidata é comparada com sua referência dentro do mesmo protocolo. A quinta divisão histórica continua sendo dado já consultado.

O plano tem 105 ajustes: duas referências históricas e 19 candidatas no protocolo do slide, sempre em cinco folds por grupos. Não há nova busca de hiperparâmetros: a RF mantém 100 árvores e a MLP pequena mantém 16 neurônios e 120 épocas com retropropagação e Adam. Além das alterações de um fator por vez, a candidata `rf_todas_etapas` ativa as oito técnicas em sequência para avaliar o efeito conjunto. CNN e outros detectores multivariados não fazem parte deste plano; a técnica de seleção de instâncias avaliada é ENN.

O controle reproduziu a média histórica da RF com sobreamostragem, 0,878817, com diferença numérica inferior a 1e-12. Os resultados completos, contagens de anomalias retiradas e limitações do novo estudo ficam em [diagnóstico](../output/preprocessamento_ordenado/diagnostico.md). Os experimentos anteriores e seus arquivos permanecem preservados. A escolha do pipeline final depende da discussão desses resultados; o teste oficial sem rótulos não participa do estudo.

### Resultado dos 105 ajustes

Na população deduplicada antes dos folds, a RF de referência teve F1-macro médio de 0,863593. Z-score para outliers obteve 0,863163; IQR, 0,824471; PCA, 0,842978; ENN, 0,860703; e a candidata com todas as etapas, 0,819205. Nenhuma dessas adições superou a referência pela média de F1. Min-Max na RF ficou praticamente empatado, 0,863589; essa diferença não demonstra superioridade de uma escala.

O IQR retirou 69,77% das anomalias somadas nos treinos dos folds e reduziu o recall médio de anomalias de 77,25% para 71,24%. As somas dos treinos se sobrepõem e não são contagens únicas da base. O filtro Z-score retirou 1,19% das anomalias dos treinos, com mudança pequena de F1. Esses resultados apoiam preservar os valores extremos na referência atual, sem confundir extremos estatísticos com erros de domínio.

Na MLP de 120 épocas, Z-score obteve 0,833964, Min-Max 0,832218, escala robusta 0,807185 e ausência de escala 0,735592. A padronização permanece a referência para essa rede; a pequena diferença entre Z-score e Min-Max não prova superioridade estatística. A normalização tem efeito específico por algoritmo e não substitui a análise de outliers.

A sequência das oito etapas e o isolamento da validação foram verificados em testes automatizados. Também corrigimos a verificação de sincronização do notebook anterior para aceitar somente diferenças CRLF/LF nos bytes das fontes incorporadas, sem alterar seu código, saídas ou a validação dos hashes de checkpoints. Mudanças de código e de caminho de destino continuam sendo rejeitadas.

Validação concluída: os 49 testes da suíte passaram com uma thread numérica por processo. O novo notebook executou suas 12 células sem erros, reutilizando os 105 ajustes conferidos; as duas imagens incorporadas correspondem aos arquivos publicados e as fontes incorporadas preservam os bytes dos módulos locais. Os 20 ajustes de MLP registram 120 épocas completas. As médias, desvios e F1 foram conferidos novamente a partir das contagens das matrizes por fold.

## Silhueta das origens treino/validação, 28/11/2026

A equipe propôs investigar a qualidade das divisões com a silhueta, esclarecendo que os dois grupos são treino e teste, e não normal/anomaly. Neste caso a métrica mede a separação geométrica das origens. Uma silhueta alta pode indicar diferença de distribuição; não é o objetivo de uma divisão representativa. A seleção de atributos continua sendo ajustada no treino, com as mesmas colunas aplicadas à validação e ao teste. O teste oficial permanece fora das decisões.

Fizemos um diagnóstico apenas nas cinco divisões internas do treino oficial, com a população deduplicada de 58.468 linhas. Em cada fold, as transformações e PCA/ANOVA são ajustados somente no treino, sem balanceamento. Foram amostrados 500 pontos de cada origem, preservando aproximadamente as proporções de classes, com três sementes e 20 embaralhamentos dos rótulos de origem como referência descritiva. Não houve novo treino de classificadores ou alteração dos splits.

As silhuetas médias por origem foram -0,000111 na referência, -0,000112 com PCA e -0,000363 com ANOVA. São próximas de zero nesta distância e amostragem; não demonstram uma separação forte e não comprovam equivalência das distribuições ou ausência de vazamento. O PCA praticamente preservou a silhueta, enquanto o F1 anterior da RF caiu de 0,863593 para 0,842978. Portanto, essa silhueta não substitui o F1 de validação para selecionar atributos. Os resultados completos estão no [diagnóstico](../output/diagnostico_divisoes/diagnostico.md).

Após discutir o significado da métrica, a equipe decidiu manter o protocolo de divisão por grupos e a avaliação de atributos pelo F1-macro de validação. A silhueta por origem permanece como diagnóstico complementar, sem orientar novas divisões, seleção de atributos ou adaptação ao teste oficial. Essa decisão diz respeito ao uso da silhueta; a escolha final entre sobreamostragem e pesos de classe permanece em discussão para a Etapa 4.

## Reavaliação completa dos classificadores, 28/11/2026

A equipe solicitou refazer os treinos e avaliações de todos os modelos, incluindo SVM em CUDA, no protocolo da professora. Fixamos as candidatas antes de executar: RF, SVM linear, SVM RBF CPU, SVM RBF CUDA, MLP pequena, MLP profunda e rede PyTorch CUDA, cada uma sem amostragem e com oversampling aleatório de razão anomaly/normal=0,5. Incluímos RF com balanced_subsample sem amostragem como controle adicional: 15 configurações, cinco folds por grupos e **75 ajustes**. Não houve nova busca de hiperparâmetros ou adaptação das divisões pelos resultados.

A população é a mesma do estudo ordenado: **58.468 registros**, sendo 54.949 normais e 3.519 anomalias. A limpeza determinística e a deduplicação antecedem os folds. As oito etapas permanecem explícitas na ordem do slide; mediana, ausência categórica, one-hot e Z-score estão ativos. Remoção de outliers, discretização, redução de atributos e ENN ficam desativados conforme as ablações anteriores. Este estudo compara classificadores nessa referência; não repete toda a busca das técnicas de pré-processamento para cada algoritmo.

Cada fold gera duas matrizes de treino, com e sem oversampling, e **a mesma matriz de validação**, preservando linhas, ordem e classes. Os oito identificadores de modelo/implementação consomem esses arquivos numéricos comuns, verificados por SHA256. Na validação, o caminho é imputação, discretização se ativa, codificação, normalização e projeção se ativa, exclusivamente por transform. Não há fit, eliminação de extremos, ENN ou balanceamento. Testes adicionais interceptam chamadas indevidas inclusive com as técnicas opcionais ativas. O teste oficial sem rótulos continua fora dos experimentos; na etapa final deverá receber somente as transformações ajustadas no treino oficial.

A SVM RBF mantém C=10, tolerância 1e-3, float64 e max_iter=-1 nos dois backends. O gamma é calculado uma vez de cada matriz de treino e enviado como número idêntico a CPU e CUDA. A implementação CUDA usa diretamente cuml.svm.SVC, com CuPy, em Ubuntu WSL2 na RTX 2050, sem fallback CPU. Os dez ajustes registraram fit_status=0. Nas dez avaliações, CPU e CUDA tiveram nove conjuntos de previsões idênticos e um conjunto com uma previsão diferente; a diferença corresponde a um falso positivo adicional na CUDA. Margens e ROC-AUC podem diferir numericamente, mesmo quando as classes previstas são iguais.

As MLPs mantêm (16,) e (64,32,16). A candidata PyTorch mantém (128,64,32,16), dropout de 0,15 após as três primeiras camadas, BCE e Adam. Os 30 ajustes de redes completaram **120 épocas cada**, sem parada antecipada, com retropropagação. As dez execuções de PyTorch usaram CUDA nativo no Windows. Bibliotecas, plataforma, parâmetros, históricos de perda, estado do solver e dispositivo efetivos estão registrados por ajuste nos resultados agregados.

| Modelo/implementação | Melhor amostragem pela média de F1 | F1-macro médio ± desvio | Precisão anomaly | Recall anomaly |
|---|---|---:|---:|---:|
| Random Forest | Over 0,5 | 0,863593 ± 0,005100 | 71,80% | 77,25% |
| RF com pesos | Sem | 0,861693 ± 0,005194 | 71,55% | 76,77% |
| Rede PyTorch CUDA | Sem | 0,850215 ± 0,005790 | 71,57% | 72,14% |
| MLP profunda | Sem | 0,845407 ± 0,003913 | 71,71% | 70,17% |
| SVM RBF CPU | Sem | 0,839881 ± 0,005369 | 72,67% | 67,22% |
| SVM RBF CUDA | Sem | 0,839825 ± 0,005391 | 72,65% | 67,22% |
| MLP pequena | Over 0,5 | 0,833964 ± 0,006049 | 63,33% | 75,78% |
| SVM linear CPU | Over 0,5 | 0,807952 ± 0,004655 | 56,86% | 73,85% |

A RF com oversampling reproduziu exatamente a referência anterior do protocolo ordenado: F1-macro 0,8635926024111727. Somando as previsões de validação, foram TN=53.881, FP=1.068, FN=801 e TP=2.718. Em relação à RF ponderada, foram 17 anomalias detectadas a mais e seis falsos positivos a menos nesta rodada. A diferença média de F1 entre as duas RF é pequena, cerca de 0,0019, e não estabelece superioridade estatística. As métricas desta população não devem ser comparadas diretamente às da rodada histórica com 69.833 linhas.

A sobreamostragem tem efeito específico por algoritmo: na rede PyTorch aumentou o recall médio de anomalias de 72,14% para 76,00%, mas reduziu a precisão de 71,57% para 64,94% e o F1-macro de 0,850215 para 0,839626. Na SVM RBF, o melhor F1 médio sem amostragem tem recall de 67,22%; com oversampling, o recall sobe para 76,05%, enquanto a precisão cai para 64,48%. Portanto, a técnica não foi adotada automaticamente para todas as arquiteturas.

Os [resultados completos](../output/comparacao_completa/diagnostico.md) incluem todas as 15 configurações, métricas por fold e por classe, matrizes de confusão, FPR/FNR, ROC-AUC, average precision, MCC e acurácia balanceada. Tempos são observacionais, pois houve processos concorrentes; ajustes GPU foram serializados por lock. Não apresentamos esses tempos como benchmark isolado de velocidade. Os solvers convergiram nos critérios registrados, a SVM linear ficou abaixo do limite e todas as redes concluíram as épocas.

Uma auditoria independente reconstruiu as divisões a partir do CSV oficial, verificou grupos sem cruzamento, cobertura dos 58.468 registros uma vez por configuração, hashes dos arquivos, parâmetros dos 75 ajustes, igualdade da validação nas duas amostragens e F1 recalculado diretamente de TP/TN/FP/FN. O [registro de verificação](../output/comparacao_completa/verificacao_execucao.json) preserva a síntese. A suíte completa passou em **60 testes**. Nenhum treino final em toda a base, arquivo de submissão ou escolha definitiva de modelo foi feito nesta reavaliação; essas decisões continuam no fechamento da Etapa 4.

## Configuração final aprovada e preservação dos concorrentes, 28/11/2026

A equipe aprovou seguir pelo protocolo da branch `feat/preprocessamento-ordem-professora` e escolheu **Random Forest com sobreamostragem 0,5**. A escolha foi posterior à reavaliação completa e mantém os parâmetros comparados: 100 árvores, Gini, sqrt, folha mínima 2, profundidade livre e semente 42. A mediana, ausência categórica, one-hot e Z-score são ajustados no treino; as demais técnicas ficam explicitamente desativadas. A decisão anterior pendente entre pesos e sobreamostragem está encerrada.

A equipe também pediu que todos os outros modelos apareçam no relatório e no GitHub. Foram preservados os códigos, notebooks, resultados e gráficos das 15 configurações, incluindo SVM linear, RBF CPU e CUDA, RF ponderada, MLP pequena, MLP profunda e rede PyTorch. O relatório final contém a tabela integral das 15 configurações e outra com as 19 alternativas do protocolo ordenado. As análises históricas permanecem acessíveis separadamente, com suas populações e limitações identificadas.

No treino final, aplicamos as regras fixas e a deduplicação aos 69.833 registros oficiais, usando os 58.468 únicos e os conflitos preservados. O oversampling gerou 82.423 exemplos (54.949 normais e 27.474 anomalias), com 120 entradas após codificação. Não houve novo ajuste de hiperparâmetros ou escolha de limiar usando o teste. O teste só foi lido para inferência depois de ajustar a RF e o pipeline; nenhum ID entrou no modelo e nenhum exemplo foi removido, reamostrado ou deduplicado no teste.

A submissão contém exatamente 24.333 IDs na ordem original, com 23.135 previsões normal e 1.198 anomaly. Essas contagens não estimam precisão, recall ou F1 do teste oficial. O gabarito continua disponível apenas à professora. O CSV está pronto para envio no Canvas e fica fora do Git, junto com dados, checkpoints e modelo serializado.

A explicabilidade segue a importância por impureza do material `Random_Forest.ipynb` e acrescenta permutação na validação interna, fundamentada na documentação oficial do scikit-learn. Foram 40 atributos, três repetições e cinco folds, totalizando 600 avaliações. As dummies de cada atributo foram permutadas em conjunto. Cada RF foi reajustada no treino e reproduziu o F1 do fold na comparação anterior. Os maiores efeitos médios apareceram em dst_bytes, protocol_type, service e hot. Importância não é causal; correlação pode diluir efeitos. Não fizemos seleção adicional de atributos com base nessas importâncias.

O notebook final contém o código de todos os modelos e identifica os resultados comparativos registrados. Por padrão executa a explicabilidade e o treino final em CPU; a opção `REFAZER_COMPARACAO=True` refaz os 75 ajustes e exige GPU. A validação local executou 26 células, conferiu as 14 fontes incorporadas e cinco gráficos, reajustou a RF e gerou o mesmo CSV **byte a byte**. SHA256: `24637127356309b0d20856848efb4428181d7cc11fdf06791f35aeff805af1da`. Os 64 testes passaram. O upload/instalação em uma sessão nova do Colab não foi testado na nuvem.

O relatório final tem cinco páginas e mantém a declaração de ferramenta/finalidade exigida no item 8 do enunciado. A autorização de integração dessa branch à main foi dada anteriormente; a entrega final preserva o histórico e todos os modelos. Nenhum envio no Canvas foi realizado automaticamente.

## Organização do repositório e revisão da declaração, 28/11/2026

A equipe solicitou separar os arquivos por responsabilidade e apresentar o projeto completo no README. Os módulos de análise, preparação, modelos e experimentos foram movidos para `src/`; geradores, orquestração e auditoria ficam em `scripts/`. Os notebooks estão separados por etapa, com os estudos anteriores em `notebooks/etapa3/historico/`. Decisões, guias e fontes do artigo ficam em `docs/`; resultados agregados permanecem em `output/` e cópias executadas em `entrega/`.

Os nomes dos módulos científicos foram preservados. Os nove arquivos que identificam os 75 ajustes da comparação mantêm seus bytes e hashes; os checkpoints anteriores continuaram válidos. No módulo final, ajustamos a localização da tabela de referência para a nova pasta. A explicabilidade foi refeita nos cinco folds, e o treino final voltou a gerar exatamente a mesma submissão, com SHA256 `24637127356309b0d20856848efb4428181d7cc11fdf06791f35aeff805af1da`.

O README passou a apresentar objetivo, etapas, estrutura, dados, execução e resultados do projeto. O guia detalhado, o mapa dos módulos e o catálogo dos notebooks complementam essa orientação. A instalação editável foi validada; os 64 testes passaram. Os notebooks de análise exploratória, comparação completa e solução final foram executados a partir da organização nova; a validação está em `output/etapa4/verificacao_organizacao.json`.

A declaração do artigo agora cita Codex e Claude conjuntamente como ferramentas de apoio à implementação, depuração, verificação de reprodução e redação, conforme a redação solicitada pela equipe. O texto principal do artigo fica em `docs/relatorio_sbc/relatorio_final_sbc.tex`; as tabelas são geradas dos CSVs públicos. A prévia SBC e a reorganização permanecem locais para revisão antes do commit e da publicação.

## Aprovação e publicação da organização e do artigo SBC, 28/11/2026

A equipe aprovou o relatório com o endereço completo e clicável do GitHub e a declaração conjunta de Codex e Claude. Também autorizou o commit e o push da reorganização na main. A versão SBC aprovada passa a ser `output/pdf/relatorio_final.pdf`; o PDF e a fonte Markdown anteriores do ReportLab foram preservados nas pastas de histórico. O gerador SBC atualiza o arquivo aprovado, e os geradores antigos escrevem no histórico.
