Detecção de intrusão em redes:<br/>pré-processamento, comparação de modelos e solução final

Davi Lucas Dias Morais · Gabriel Marques Fantini<br/>Julia Nathalia Sebastião Pinto · Thiago Tavares Willcox Noronha<br/>Túlio Geraldo da Costa Silva

Pontifícia Universidade Católica de Minas Gerais<br/>Ciência da Computação - Belo Horizonte<br/>Inteligência Artificial · Prof.ª Cristiane Neri Nobre · Grupo 3 · 28/11/2026

<b>Resumo.</b> Comparamos técnicas de pré-processamento e três famílias de classificadores na base oficial da competição. A ordem orientada em aula foi aplicada com ajuste exclusivo no treino e transformações na validação. Após deduplicação, 58.468 registros foram avaliados em cinco folds por grupos. A reavaliação de todos os modelos produziu 75 ajustes; a Random Forest com sobreamostragem obteve F1-macro médio de 0,8636 ± 0,0051. A configuração foi aprovada para o treino final e a geração de 24.333 previsões. A explicabilidade utiliza importância por impureza e permutação na validação. O desempenho no teste oficial depende do gabarito da professora.

<b>Abstract.</b> We compare preprocessing strategies and three classifier families on the official intrusion-detection dataset. Transformations are fitted only on training folds. Grouped five-fold validation covers 58,468 deduplicated records. Among 75 fits, Random Forest with random oversampling achieved a mean macro-F1 of 0.8636 ± 0.0051. The selected pipeline generates 24,333 test predictions. Feature importance is assessed on validation data; official test scores remain unavailable.

1. Objetivo, dados e protocolo de avaliação

O objetivo é comparar escolhas de preparação e classificação com F1-macro, evitando que o desbalanceamento seja ocultado pela acurácia [1]. O treino oficial contém 69.833 registros: 65.754 normais e 4.079 anomalias. O teste oficial contém 24.333 IDs e não disponibiliza a classe. A divisão oficial entre arquivos foi preservada.

Aplicamos regras fixas de limpeza e deduplicação às entradas C corrigidas mais classe antes da validação: restam 54.949 normais e 3.519 anomalias. Rótulos conflitantes são preservados. Usamos StratifiedGroupKFold, cinco folds, shuffle e semente 42; entradas iguais não cruzam treino e validação. Cada registro recebe uma previsão de validação por configuração. Os folds internos não substituem o teste oficial.

A avaliação é exploratória: o treino já foi consultado no desenvolvimento. Os hiperparâmetros desta rodada foram fixados antes da execução. Desvios entre folds são descritivos; não demonstram superioridade estatística.


---


2. Pré-processamento: ordem, alternativas e justificativas

Após a limpeza fixa, o fluxo é: outliers, imputação, discretização, codificação, normalização, redução de atributos, seleção de instâncias, balanceamento e classificador [2]. Limites, estatísticas, categorias e projeções são aprendidos no treino. A validação/teste recebe somente transform, na mesma ordem; não remove outliers, instâncias ou duplicatas e não sofre balanceamento.

A versão C mantém 40 atributos: excluímos a constante num_outbound_cmds, cinco derivados redundantes e três sinais de origem não confirmada (score_ids_legado, tipo_alerta_soc e tempo_resposta_analista_min). A associação com a classe foi investigada, mas não prova vazamento; a exclusão destes três sinais é conservadora. Espaços/caixa nominais são corrigidos; bytes/duração negativos e taxas fora do domínio viram ausências. Conflitos de classe permanecem.

Alteração da referência | F1-macro | Recall anomaly

RF: referência aprovada | 0,8636 | 77,25%

RF: Min-Max | 0,8636 | 77,25%

RF: sem escala | 0,8635 | 77,25%

RF: escala robusta | 0,8634 | 77,23%

RF: outliers Z-score 3 | 0,8632 | 77,23%

RF: códigos inteiros | 0,8631 | 77,06%

RF: ENN 3 | 0,8607 | 77,96%

RF: 5 intervalos por quantis | 0,8585 | 76,54%

RF: 5 intervalos uniformes | 0,8536 | 75,49%

RF: subamostragem 0,5 | 0,8510 | 77,91%

RF: sem balanceamento | 0,8482 | 69,64%

RF: PCA 60 | 0,8430 | 73,25%

RF: ANOVA 60 | 0,8388 | 73,19%

MLP: Z-score | 0,8340 | 75,78%

MLP: Min-Max | 0,8322 | 75,28%

RF: outliers IQR 1,5 | 0,8245 | 71,24%

RF: oito técnicas ativas | 0,8192 | 75,06%

MLP: escala robusta | 0,8072 | 72,79%

MLP: sem escala | 0,7356 | 71,26%

<b>Tabela 1.</b> Médias em cinco folds da população de 58.468 registros. A referência RF usa mediana, ausência categórica, one-hot, Z-score e oversampling 0,5; a MLP de referência tem 16 neurônios e 120 épocas. Cada linha altera um fator, exceto a configuração com oito técnicas. PCA e ANOVA usam até 60 entradas; ENN usa três vizinhos; discretização usa cinco intervalos.

Mantivemos extremos: IQR retirou 69,77% das anomalias somadas nos treinos dos folds e piorou o F1; Z-score 3 não superou a referência. PCA, ANOVA, ENN e discretização também não melhoraram sua média. Os dois balanceamentos foram comparados: oversampling 0,5 superou undersampling 0,5 e ausência de balanceamento para a RF.

A mediana é uma referência simples e robusta. No estudo histórico com árvore, KNN atingiu 0,8570 versus 0,8543 da mediana; esse ganho não é automaticamente transferível à RF. One-hot evita impor ordem às categorias de service (67 categorias no diagnóstico), e categorias novas são ignoradas sem alterar as colunas. Z-score permanece como referência comum, com benefício claro nas redes; as escalas da RF ficaram praticamente empatadas. Os resultados históricos completos estão no GitHub e pertencem a outra população/protocolo.


---


3. Comparação completa dos classificadores

Comparamos três famílias: Random Forest, SVM e redes neurais. Há oito implementações/controles e 15 configurações: sete em duas versões de amostragem, mais RF ponderada. Todas usam as mesmas matrizes por fold/versão, conferidas por SHA256. São 75 ajustes, com validação idêntica entre as versões sem/com oversampling.

Modelo | Amostragem | F1-macro ± s | Precisão A | Recall A

Random Forest | Over 0,5 | 0,8636 ± 0,0051 | 71,80% | 77,25%

RF com pesos | Sem | 0,8617 ± 0,0052 | 71,55% | 76,77%

RN PyTorch CUDA | Sem | 0,8502 ± 0,0058 | 71,57% | 72,14%

Random Forest | Sem | 0,8482 ± 0,0082 | 73,33% | 69,64%

MLP profunda | Sem | 0,8454 ± 0,0039 | 71,71% | 70,17%

SVM RBF CPU | Sem | 0,8399 ± 0,0054 | 72,67% | 67,22%

SVM RBF CUDA | Sem | 0,8398 ± 0,0054 | 72,65% | 67,22%

RN PyTorch CUDA | Over 0,5 | 0,8396 ± 0,0071 | 64,94% | 76,00%

SVM RBF CPU | Over 0,5 | 0,8383 ± 0,0066 | 64,48% | 76,05%

SVM RBF CUDA | Over 0,5 | 0,8383 ± 0,0066 | 64,48% | 76,05%

MLP pequena | Over 0,5 | 0,8340 ± 0,0060 | 63,33% | 75,78%

MLP pequena | Sem | 0,8337 ± 0,0064 | 72,28% | 65,37%

MLP profunda | Over 0,5 | 0,8325 ± 0,0107 | 63,44% | 74,95%

SVM linear CPU | Over 0,5 | 0,8080 ± 0,0047 | 56,86% | 73,85%

SVM linear CPU | Sem | 0,7915 ± 0,0043 | 72,74% | 51,72%

<b>Tabela 2.</b> Todas as 15 configurações reavaliadas no protocolo da professora. A = anomaly. Valores são médias por fold; s é o desvio amostral. CPU/CUDA são implementações da SVM, e as redes são arquiteturas da mesma família.

<b>Parâmetros.</b> RF: 100 árvores, Gini, sqrt, folha mínima 2 e profundidade livre; controle ponderado: balanced_subsample. SVM linear: C=0,1, dual=False, tolerância 1e-4 e limite 100.000. RBF: C=10, tolerância 1e-3, max_iter=-1, float64 e gamma calculado no treino, idêntico nos dois backends. MLPs: (16,) e (64,32,16); PyTorch: (128,64,32,16), dropout 0,15 e BCE. Redes usam ReLU, Adam, lotes 512 e 120 épocas completas, com retropropagação.

A SVM CUDA executou diretamente cuML no Ubuntu WSL2, na RTX 2050, sem fallback CPU. Os dez ajustes tiveram sucesso do otimizador; CPU e CUDA diferiram em uma previsão ao todo. PyTorch também usou a GPU. Tempos registrados são observacionais, com processos concorrentes e lock para serializar GPU.

A RF com oversampling teve a maior média. A diferença para a RF ponderada foi 0,0019; foram 17 anomalias detectadas a mais e seis falsos alarmes a menos nesta rodada. A rede PyTorch obteve seu melhor F1 sem sobreamostragem. Portanto, balancear não foi considerado automaticamente vantajoso para todo classificador.


---


4. Modelo escolhido, métricas e explicabilidade

A equipe aprovou a RF com sobreamostragem por sua maior média de F1-macro e pelo compromisso entre precisão e recuperação de anomalias. Essa escolha não implica que ela seja superior para todos os hiperparâmetros ou bases.

Métrica na validação interna | Resultado

F1-macro médio ± desvio | 0,863593 ± 0,005100

Precisão / recall / F1 de anomaly | 71,80% / 77,25% / 0,7442

Acurácia / acurácia balanceada | 96,80% / 87,66%

ROC-AUC / average precision / MCC | 0,8914 / 0,6170 / 0,7278

Matriz somada: TN / FP / FN / TP | 53.881 / 1.068 / 801 / 2.718

FPR / FNR da matriz somada | 1,94% / 22,76%

<b>Tabela 3.</b> Médias por fold, exceto matriz e taxas explicitamente calculadas da soma. Cada registro foi avaliado uma vez. As métricas por classe e fold, inclusive especificidade e valor preditivo negativo, estão nos CSVs públicos.

<b>Figura 1.</b> Queda média de F1-macro ao permutar um atributo original na validação: cinco folds e três repetições, 600 avaliações. As dummies da mesma coluna são permutadas juntas. Cada RF é ajustada só no treino e reproduz a referência daquele fold. A análise não usa o teste oficial.

Os maiores efeitos de permutação foram observados em dst_bytes, protocol_type, service, hot. A importância por redução de impureza do modelo final também foi registrada, conforme o notebook Random_Forest.ipynb [2]. Como ela pode favorecer alta cardinalidade, a permutação em validação é o complemento principal [3]. As importâncias são específicas do modelo, podem ser diluídas por correlação e não têm interpretação causal. Não selecionamos atributos novamente a partir delas.


---


5. Treino final, reprodução e entrega

O pipeline escolhido foi reajustado em todo o treino oficial, mantendo a limpeza e a deduplicação aprovadas. Dos 69.833 registros originais, 58.468 únicos foram usados; o oversampling gerou 82.423 exemplos (54.949 normais e 27.474 anomalias). A RF final tem 120 entradas codificadas. A ordem oficial dos arquivos não foi alterada para criar outro conjunto de teste.

No teste, ID foi excluído das entradas e preservado para a submissão. As mesmas regras fixas foram aplicadas antes de imputação, codificação e escala por transform, sem fit, remoção de linhas ou balanceamento. O CSV contém 24.333 linhas, cabeçalho id,class_prevista, IDs idênticos e na mesma ordem. Foram previstas 23.135 instâncias normais e 1.198 anomalias; essas contagens não medem qualidade.

<b>O F1-macro, a precisão, o recall e o ranking do teste oficial ainda não são conhecidos.</b> Dependem da avaliação da professora com o gabarito [1]. Não usamos rótulos inferidos como verdade nem reajustamos o modelo a partir da distribuição das previsões.

<b>Reprodução.</b> O notebook 04 incorpora as funções e gera submissao_3.csv com os três arquivos oficiais. Por padrão mostra os agregados registrados dos concorrentes e executa a etapa final em CPU. Ativar REFAZER_COMPARACAO refaz os 75 ajustes e exige GPU; o notebook 03 permanece dedicado à comparação integral. Os notebooks 01, 02 e do estudo de ordem preservam as análises e alternativas anteriores.

O GitHub contém os códigos, notebooks, resultados agregados, gráficos e decisões de <b>todos os modelos</b>. As bases, modelos serializados, checkpoints e previsões por ID ficam fora do Git. A auditoria dos 75 ajustes verificou hashes, grupos, cobertura, épocas e F1 recalculado das matrizes. A submissão é validada por cabeçalho, IDs, ordem, ausência de vazios e classes permitidas.

<link href="https://github.com/JuliaSebastiao/nsl-kdd-intrusion-detection" color="#174a73"><u>GitHub do projeto</u></link><br/><link href="https://github.com/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/main/04_entrega_final_colab.ipynb" color="#174a73"><u>Notebook final no GitHub</u></link><br/><link href="https://colab.research.google.com/github/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/main/04_entrega_final_colab.ipynb" color="#174a73"><u>Abrir a entrega final no Colab</u></link><br/><link href="https://github.com/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/main/03_comparacao_completa_ordem_professora_colab.ipynb" color="#174a73"><u>Comparação completa dos modelos</u></link>

<b>SHA256 de submissao_3.csv:</b><br/>24637127356309b0d20856848efb4428<br/>181d7cc11fdf06791f35aeff805af1da

Referências e declaração de apoio

[1] NOBRE, C. N. <i>Trabalho em Competição: Detecção de Intrusão em Redes.</i> Enunciado e arquivos oficiais do Canvas. PUC Minas, 2026.<br/>[2] Material da disciplina de Inteligência Artificial. Partes 3 a 9 de pré-processamento; <i>Random_Forest.ipynb, CrossValidationAD_RF.ipynb</i> e <i>RNA.ipynb</i>. PUC Minas, 2026.<br/>[3] SCIKIT-LEARN. <link href="https://scikit-learn.org/stable/modules/permutation_importance.html" color="#174a73"><u>Permutation feature importance</u></link>. Documentação oficial, consultada em 28 nov. 2026.

<b>Apoio de ferramenta.</b> Codex foi utilizado para apoio à implementação, depuração, verificação de reprodução e redação. As escolhas metodológicas foram discutidas com a equipe. A revisão e a entrega são de responsabilidade dos autores, conforme a declaração exigida no item 8 do enunciado.
