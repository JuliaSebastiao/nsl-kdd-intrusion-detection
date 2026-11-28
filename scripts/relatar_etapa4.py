"""Figuras e diagnóstico da escolha final, preservando todos os concorrentes."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def gerar(saida):
    saida=Path(saida)
    for nome,coluna,titulo in [('importancia_permutacao.csv','queda_f1_media','Permutação conjunta por atributo: validação em cinco folds'),
                              ('importancia_mdi.csv','importancia_mdi','Importância por redução de impureza: RF final')]:
        df=pd.read_csv(saida/nome).head(12).iloc[::-1]
        fig,ax=plt.subplots(figsize=(9,5))
        ax.barh(df.atributo,df[coluna],color='#254d73')
        ax.set(title=titulo,xlabel='Queda média de F1-macro' if 'permutacao' in nome else 'Fração da importância total')
        fig.tight_layout();fig.savefig(saida/nome.replace('.csv','.png'),dpi=160,bbox_inches='tight');plt.close(fig)
    mf=json.loads((saida/'manifesto_final.json').read_text(encoding='utf-8'))
    texto=f'''# Etapa 4: Random Forest com sobreamostragem

A equipe aprovou esta configuração após comparar todos os modelos na ordem de pré-processamento da professora. Os códigos, notebooks e métricas dos outros classificadores permanecem preservados em `output/comparacao_completa/` e nos notebooks da Etapa 3. Não foram descartados nem substituídos pelos resultados do modelo escolhido.

O treino final usa os {mf['linhas_treino_original']:,} registros oficiais, com a mesma limpeza determinística e deduplicação do protocolo aprovado: restam {mf['linhas_treino_deduplicado']:,}. O oversampling atua só no treino, gerando {mf['linhas_apos_balanceamento']:,} exemplos, {mf['classes_apos_balanceamento']}. A RF mantém 100 árvores, folha mínima 2, sqrt, Gini e semente 42. Não há novo split oficial, busca de parâmetros ou ajuste do limiar pelo teste.

O teste oficial tem {mf['teste']['linhas']:,} linhas. ID é preservado e excluído das entradas; a classe está ausente. As mesmas regras fixas de limpeza são aplicadas, seguidas de imputação, codificação e escala por transform. Não há fit, exclusão de extremos, seleção de instâncias, deduplicação ou balanceamento no teste.

`submissao_3.csv` possui as colunas id,class_prevista e exatamente uma linha por ID, na mesma ordem. As previsões foram {mf['submissao']['classes_previstas']}. Essas contagens não são métricas de desempenho. **F1, precisão, recall e ranking no teste oficial dependem do gabarito da professora.**

SHA256 da submissão: `{mf['submissao']['sha256']}`.

## Explicabilidade

`importancia_mdi.csv` agrupa as importâncias da RF final por atributo original, como no notebook Random_Forest.ipynb da matéria. Essa medida de treino pode favorecer variáveis de alta cardinalidade. A análise principal adicional é a permutação na validação: três repetições, cinco folds, 40 atributos. Todas as dummies de uma variável são permutadas juntas para manter códigos válidos. Cada RF é reajustada apenas no treino do fold e reproduz a referência de F1. Não é usado o teste oficial nem são removidas colunas após ver as importâncias.

As importâncias descrevem a dependência destes modelos; não são relações causais. Correlações entre variáveis podem diluir efeitos e gerar combinações pouco usuais nas permutações. Os desvios são descritivos, pois repetições e folds são dependentes. A [documentação oficial](https://scikit-learn.org/stable/modules/permutation_importance.html) fundamenta a interpretação.

## Reprodução e publicação

O notebook 04 contém todas as funções necessárias e gera o CSV com os três arquivos oficiais. Ele inclui também o código da comparação completa; por padrão mostra os agregados registrados e executa o treino final em CPU. Ativar REFAZER_COMPARACAO exige GPU e refaz os 75 ajustes. A cópia 03 permanece dedicada à reavaliação completa de todos os modelos.

Dados, modelos serializados, checkpoints e previsões por linha ficam fora do Git. O GitHub contém código, notebooks, resultados agregados, explicações e relatório. O CSV local está pronto para envio no Canvas; não foi enviado automaticamente.
'''
    (saida/'diagnostico.md').write_text(texto,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--saida',default='output/etapa4');a=p.parse_args();gerar(a.saida)
