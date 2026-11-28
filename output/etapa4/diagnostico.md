# Etapa 4: Random Forest com sobreamostragem

A equipe aprovou esta configuração após comparar todos os modelos na ordem de pré-processamento da professora. Os códigos, notebooks e métricas dos outros classificadores permanecem preservados em `output/comparacao_completa/` e nos notebooks da Etapa 3. Não foram descartados nem substituídos pelos resultados do modelo escolhido.

O treino final usa os 69,833 registros oficiais, com a mesma limpeza determinística e deduplicação do protocolo aprovado: restam 58,468. O oversampling atua só no treino, gerando 82,423 exemplos, {'normal': 54949, 'anomaly': 27474}. A RF mantém 100 árvores, folha mínima 2, sqrt, Gini e semente 42. Não há novo split oficial, busca de parâmetros ou ajuste do limiar pelo teste.

O teste oficial tem 24,333 linhas. ID é preservado e excluído das entradas; a classe está ausente. As mesmas regras fixas de limpeza são aplicadas, seguidas de imputação, codificação e escala por transform. Não há fit, exclusão de extremos, seleção de instâncias, deduplicação ou balanceamento no teste.

`submissao_3.csv` possui as colunas id,class_prevista e exatamente uma linha por ID, na mesma ordem. As previsões foram {'normal': 23135, 'anomaly': 1198}. Essas contagens não são métricas de desempenho. **F1, precisão, recall e ranking no teste oficial dependem do gabarito da professora.**

SHA256 da submissão: `24637127356309b0d20856848efb4428181d7cc11fdf06791f35aeff805af1da`.

## Explicabilidade

`importancia_mdi.csv` agrupa as importâncias da RF final por atributo original, como no notebook Random_Forest.ipynb da matéria. Essa medida de treino pode favorecer variáveis de alta cardinalidade. A análise principal adicional é a permutação na validação: três repetições, cinco folds, 40 atributos. Todas as dummies de uma variável são permutadas juntas para manter códigos válidos. Cada RF é reajustada apenas no treino do fold e reproduz a referência de F1. Não é usado o teste oficial nem são removidas colunas após ver as importâncias.

As importâncias descrevem a dependência destes modelos; não são relações causais. Correlações entre variáveis podem diluir efeitos e gerar combinações pouco usuais nas permutações. Os desvios são descritivos, pois repetições e folds são dependentes. A [documentação oficial](https://scikit-learn.org/stable/modules/permutation_importance.html) fundamenta a interpretação.

## Reprodução e publicação

O notebook 04 contém todas as funções necessárias e gera o CSV com os três arquivos oficiais. Ele inclui também o código da comparação completa; por padrão mostra os agregados registrados e executa o treino final em CPU. Ativar REFAZER_COMPARACAO exige GPU e refaz os 75 ajustes. A cópia 03 permanece dedicada à reavaliação completa de todos os modelos.

Dados, modelos serializados, checkpoints e previsões por linha ficam fora do Git. O GitHub contém código, notebooks, resultados agregados, explicações e relatório. O CSV local está pronto para envio no Canvas; não foi enviado automaticamente.
