# Diagnóstico das divisões por silhueta

Os dois grupos são **origem treino e origem validação interna**, não as classes normal/anomaly. Não foi executado K-means: a silhueta recebe diretamente esses dois rótulos de origem.

## Como interpretar

Uma silhueta positiva alta representa conjuntos geometricamente separados na representação e distância escolhidas. Para uma divisão que pretende representar a mesma população, isso pode indicar diferença de distribuição, e não uma boa divisão. Valores próximos de zero são compatíveis com sobreposição; não comprovam equivalência, ausência de vazamento ou qualidade do classificador. Valores negativos também não significam automaticamente um split errado.

## Protocolo

Foram usadas as mesmas cinco divisões por grupos do estudo deduplicado (58,468 linhas), com 500 pontos de cada origem por amostra, três representações e 3 sementes de amostragem. As classes foram usadas somente para preservar suas proporções nas amostras e para ajustar ANOVA no treino. Os dois rótulos da silhueta são as origens.

Mediana, codificação, escala e PCA/ANOVA aprendem exclusivamente no treino do fold. O diagnóstico ocorre antes do balanceamento e sem remoção de linhas. O teste oficial sem rótulos não participa. Nenhum classificador novo foi treinado e nenhuma divisão, lista de atributos ou configuração final foi escolhida por estas silhuetas.

## Resultados

| Representação | Silhueta por origem | Desvio entre amostras | Referência com origens embaralhadas | F1 da RF no estudo anterior |
|---|---:|---:|---:|---:|
| referencia | -0.000111 | 0.000891 | 0.000044 | 0.863593 |
| pca60 | -0.000112 | 0.000891 | 0.000044 | 0.842978 |
| filtro60 | -0.000363 | 0.000859 | 0.000008 | 0.838821 |

O desvio é descritivo: os folds e amostras se sobrepõem e não são repetições independentes. A referência embaralhada também não é um limiar universal. Os F1 foram recuperados do experimento anterior, com a mesma população, folds e representação; não foram recalculados ou usados para alterar os grupos neste diagnóstico.

## Consequência para seleção de atributos

Seleção de atributos é ajustada no treino; a validação e o teste recebem os mesmos atributos. Não se selecionam atributos separadamente no teste. Uma representação que reduz a silhueta entre origens não necessariamente melhora a discriminação de normal/anomaly. Remover informação útil pode tornar as origens menos distinguíveis e piorar a classificação.

Para testar uma nova seleção, o critério principal continua sendo o F1-macro na validação interna, com avaliação externa por grupos. A silhueta por origem pode entrar como diagnóstico auxiliar. Não deve ser maximizada para escolher splits, nem usada para adaptar atributos com base no teste oficial. Não há garantia de ausência de diferenças em características que a distância euclidiana ou as pequenas amostras não capturaram.
