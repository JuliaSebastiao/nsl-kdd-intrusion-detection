# Comparação completa na ordem da professora

A base de origem tem 69.833 linhas. Após limpeza determinística e deduplicação das entradas C mais classe, esta rodada usa **58,468 registros**: {'normal': 54949, 'anomaly': 3519}. Conflitos de classe são preservados e entradas iguais ficam no mesmo grupo.

## Protocolo comum

São **75 ajustes**, nas mesmas cinco divisões por grupos: sete modelos/implementações em duas versões de balanceamento e RF com pesos como controle sem amostragem. Hiperparâmetros foram fixados antes da execução. A rodada é exploratória: não há um novo teste independente, e os resultados do teste oficial sem rótulos não são conhecidos.

A ordem é: limpeza e deduplicação antes dos folds; depois, outliers, imputação, discretização, codificação, normalização, redução de atributos, seleção de instâncias, balanceamento e modelo. A referência mantém mediana, ausência explícita, one-hot e Z-score. Outliers, discretização, PCA e ENN ficam explicitamente desativados, conforme os experimentos anteriores.

Para cada fold há uma matriz sem amostragem e uma com oversampling de razão anomaly/normal=0,5. Todos os modelos da mesma versão recebem exatamente o mesmo arquivo numérico, verificado por hash. A RF ponderada é o controle adicional, com balanced_subsample e sem oversampling.

## Caminho da validação

A validação recebe imputação, discretização quando ativa, codificação, normalização e projeção quando ativa, nessa ordem, usando somente parâmetros aprendidos no treino. Não há fit, remoção de outliers, ENN, escolha própria de atributos ou balanceamento na validação. Todas as linhas, índices e proporções de classes são preservados. Os testes verificam essas regras inclusive com etapas opcionais ativas. auditoria_preprocessamento.csv registra a evidência por fold.

## Modelos

- RF: 100 árvores, profundidade livre, folha mínima 2, sqrt, Gini, semente 42. Controle com balanced_subsample.
- SVM linear: C=0,1, dual=False, tolerância 1e-4, limite de 100.000 iterações, conferindo convergência.
- SVM RBF CPU e CUDA: C=10, tolerância 1e-3, max_iter=-1. O gamma numérico é calculado da matriz de treino de cada versão e enviado igualmente aos dois backends. Ambos recebem dados float64.
- MLP pequena: (16,); MLP profunda: (64,32,16). ReLU e Adam por 120 épocas completas.
- Rede PyTorch CUDA: (128,64,32,16), ReLU, dropout 0,15, BCE e Adam, retropropagação explícita por 120 épocas completas, semente 42 e algoritmos determinísticos. Não há parada antecipada.

SVM CUDA usa diretamente cuml.svm.SVC com arrays CuPy; não usa cuml.accel nem fallback CPU. Nesta execução, os dispositivos registrados foram NVIDIA GeForce RTX 2050. As plataformas de cada backend estão registradas por ajuste. As versões efetivamente usadas, estados dos solvers e épocas estão em resultados.json. A instalação local de CUDA foi isolada em temp/.

## Resultados nas mesmas condições

| Modelo | Amostragem | F1-macro médio | Desvio | Precisão anomaly | Recall anomaly | Elegível |
|---|---|---:|---:|---:|---:|---|
| Random Forest | over | 0.863593 | 0.005100 | 71.80% | 77.25% | True |
| RF com pesos | sem | 0.861693 | 0.005194 | 71.55% | 76.77% | True |
| Rede profunda PyTorch CUDA | sem | 0.850215 | 0.005790 | 71.57% | 72.14% | True |
| Random Forest | sem | 0.848202 | 0.008185 | 73.33% | 69.64% | True |
| MLP profunda | sem | 0.845407 | 0.003913 | 71.71% | 70.17% | True |
| SVM RBF CPU | sem | 0.839881 | 0.005369 | 72.67% | 67.22% | True |
| SVM RBF CUDA | sem | 0.839825 | 0.005391 | 72.65% | 67.22% | True |
| Rede profunda PyTorch CUDA | over | 0.839626 | 0.007088 | 64.94% | 76.00% | True |
| SVM RBF CPU | over | 0.838320 | 0.006645 | 64.48% | 76.05% | True |
| SVM RBF CUDA | over | 0.838320 | 0.006645 | 64.48% | 76.05% | True |
| MLP pequena | over | 0.833964 | 0.006049 | 63.33% | 75.78% | True |
| MLP pequena | sem | 0.833716 | 0.006356 | 72.28% | 65.37% | True |
| MLP profunda | over | 0.832478 | 0.010723 | 63.44% | 74.95% | True |
| SVM linear CPU | over | 0.807952 | 0.004655 | 56.86% | 73.85% | True |
| SVM linear CPU | sem | 0.791485 | 0.004280 | 72.74% | 51.72% | True |

A maior média elegível foi **Random Forest / over**, F1-macro **0.863593 ± 0.005100**. A maior média não estabelece superioridade estatística nem garante o resultado do teste oficial.

## Métricas e limites

As tabelas por fold incluem precisão, recall e F1 de ambas as classes, TP, TN, FP, FN, taxas de falsos positivos/negativos, especificidade, valor preditivo negativo, ROC-AUC, average precision, MCC e acurácia balanceada. Matrizes somadas representam uma previsão externa por registro e configuração; F1 calculado da matriz somada difere da média dos folds.

CPU/CUDA podem produzir diferenças numéricas por usarem solvers diferentes. paridade_svm_cpu_cuda.csv compara as previsões das mesmas instâncias, parâmetros e matrizes. Iterações de otimizadores diferentes não são diretamente comparáveis a épocas das redes.

Os tempos são observacionais: CPU e GPU tiveram processos concorrentes, com uma thread numérica por processo e ajustes GPU serializados por lock. Transferência CUDA é registrada separadamente. Não são um benchmark de desempenho isolado. As perdas das redes são diagnósticos de cada implementação, não um critério para comparar arquiteturas.

As métricas desta população deduplicada não devem ser misturadas às da comparação antiga com 69.833 observações. Não houve treino final em toda a base, previsão do teste oficial, submissão ao Canvas ou adoção automática de um modelo final. Essas decisões continuam na etapa de fechamento da entrega. Dados por linha e modelos ficam em temp/, fora do Git.
