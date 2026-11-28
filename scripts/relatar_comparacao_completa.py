"""Figuras e discussao da comparacao comum, sem treinar classificadores."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOMES={'rf':'Random Forest','rf_pesos':'RF com pesos','svm_linear':'SVM linear CPU',
       'svm_rbf_cpu':'SVM RBF CPU','svm_rbf_cuda':'SVM RBF CUDA','mlp_pequena':'MLP pequena',
       'mlp_profunda':'MLP profunda','pytorch_cuda':'Rede profunda PyTorch CUDA'}

def gerar(destino,saida):
    destino=Path(destino);saida=Path(saida)
    df=pd.read_csv(saida/'comparacao_modelos.csv')
    folds=pd.read_csv(saida/'resultados_por_divisao.csv')
    reg=json.loads((saida/'resultados.json').read_text(encoding='utf-8'))
    mf=json.loads((destino/'manifesto.json').read_text(encoding='utf-8'))
    dispositivos=sorted({r['gpu'] for r in reg['execucoes'] if r.get('gpu')})
    def salvar(fig,nome):
        fig.tight_layout();fig.savefig(saida/nome,dpi=150,bbox_inches='tight');plt.close(fig)
    tabela=df.sort_values('f1_macro_media')
    labels=[NOMES[r.modelo]+(' + over' if r.preparo=='over' else ' sem amostragem') for r in tabela.itertuples()]
    fig,ax=plt.subplots(figsize=(11,8))
    ax.barh(labels,tabela.f1_macro_media,xerr=tabela.f1_macro_desvio,capsize=3)
    ax.set(xlim=(0,1),xlabel='F1-macro: média e desvio amostral entre cinco folds',
           title='Todos os modelos - mesma população e mesmo pré-processamento por versão')
    salvar(fig,'f1_todas_configuracoes.png')
    melhores=df[df.elegivel].sort_values('f1_macro_media',ascending=False).drop_duplicates('modelo')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for ax,r in zip(axes.flat,melhores.itertuples()):
        cm=np.array([[r.tn_total,r.fp_total],[r.fn_total,r.tp_total]])
        ax.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',
                                     color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=[0,1],xticklabels=['normal','anomaly'],yticks=[0,1],yticklabels=['normal','anomaly'],
               xlabel='Previsto',ylabel='Real',title=NOMES[r.modelo]+' / '+r.preparo)
    for ax in axes.flat[len(melhores):]:ax.axis('off')
    salvar(fig,'matrizes_confusao.png')
    fig,axes=plt.subplots(3,2,figsize=(11,10))
    for ax,(nome,prep) in zip(axes.flat,[(n,p) for n in ('mlp_pequena','mlp_profunda','pytorch_cuda') for p in ('sem','over')]):
        curvas=[r['perdas'] for r in reg['execucoes'] if r['modelo']==nome and r['preparo']==prep]
        for c in curvas:
            if len(c)!=120:raise ValueError('Historico de epocas incompleto')
            ax.plot(range(1,121),c,alpha=.5,linewidth=.8)
        ax.set(title=NOMES[nome]+' / '+prep,xlabel='Época',ylabel='Perda de treino')
    salvar(fig,'perdas_redes.png')
    paridades=[]
    for a in mf['assets']:
        rs=[]
        for nome in ('svm_rbf_cpu','svm_rbf_cuda'):
            f=destino/'resultados'/f"{nome}_{a['preparo']}_fold{a['fold']}.json"
            rs.append(json.loads(f.read_text(encoding='utf-8')))
        cpu,gpu=rs
        if cpu['parametros']!=gpu['parametros'] or cpu['asset_sha256']!=gpu['asset_sha256']:
            raise AssertionError('CPU/CUDA receberam parametros ou matrizes diferentes')
        pred_cpu=np.asarray(cpu['pred_codigos']);pred_gpu=np.asarray(gpu['pred_codigos'])
        paridades.append({'fold':a['fold'],'preparo':a['preparo'],
                          'concordancia_previsoes':float(np.mean(pred_cpu==pred_gpu)),
                          'previsoes_diferentes':int(np.sum(pred_cpu!=pred_gpu)),
                          'correlacao_escores':float(np.corrcoef(cpu['escores_anomalia'],gpu['escores_anomalia'])[0,1]),
                          'ajuste_cpu_s':cpu['segundos_ajuste'],'ajuste_cuda_s':gpu['segundos_ajuste'],
                          'transferencia_cuda_s':gpu.get('segundos_transferencia'),
                          'elegivel_cpu':cpu['elegivel'],'elegivel_cuda':gpu['elegivel']})
    pd.DataFrame(paridades).to_csv(saida/'paridade_svm_cpu_cuda.csv',index=False)
    auditoria=[]
    for a in mf['assets']:
        v=a['validacao']
        auditoria.append({'fold':a['fold'],'preparo':a['preparo'],'treino_linhas':a['linhas_treino'],
                          'validacao_linhas':a['linhas_validacao'],'atributos':a['atributos'],
                          'treino_normal':a['classes_treino']['normal'],
                          'treino_anomaly':a['classes_treino']['anomaly'],
                          'validacao_normal':a['classes_validacao']['normal'],
                          'validacao_anomaly':a['classes_validacao']['anomaly'],
                          **v,'asset_sha256':a['sha256']})
    pd.DataFrame(auditoria).to_csv(saida/'auditoria_preprocessamento.csv',index=False)
    texto=['# Comparação completa na ordem da professora','',
           f"A base de origem tem 69.833 linhas. Após limpeza determinística e deduplicação das entradas C "
           f"mais classe, esta rodada usa **{mf['registros']:,} registros**: {mf['classes']}. "
           'Conflitos de classe são preservados e entradas iguais ficam no mesmo grupo.','',
           '## Protocolo comum','',
           'São **75 ajustes**, nas mesmas cinco divisões por grupos: sete modelos/implementações em duas '
           'versões de balanceamento e RF com pesos como controle sem amostragem. Hiperparâmetros foram '
           'fixados antes da execução. A rodada é exploratória: não há um novo teste independente, e '
           'os resultados do teste oficial sem rótulos não são conhecidos.','',
           'A ordem é: limpeza e deduplicação antes dos folds; depois, outliers, imputação, discretização, '
           'codificação, normalização, redução de atributos, seleção de instâncias, balanceamento e modelo. '
           'A referência mantém mediana, ausência explícita, one-hot e Z-score. Outliers, discretização, '
           'PCA e ENN ficam explicitamente desativados, conforme os experimentos anteriores.','',
           'Para cada fold há uma matriz sem amostragem e uma com oversampling de razão anomaly/normal=0,5. '
           'Todos os modelos da mesma versão recebem exatamente o mesmo arquivo numérico, verificado por hash. '
           'A RF ponderada é o controle adicional, com balanced_subsample e sem oversampling.','',
           '## Caminho da validação','',
           'A validação recebe imputação, discretização quando ativa, codificação, normalização e projeção '
           'quando ativa, nessa ordem, usando somente parâmetros aprendidos no treino. Não há fit, remoção '
           'de outliers, ENN, escolha própria de atributos ou balanceamento na validação. Todas as linhas, '
           'índices e proporções de classes são preservados. Os testes verificam essas regras inclusive '
           'com etapas opcionais ativas. auditoria_preprocessamento.csv registra a evidência por fold.','',
           '## Modelos','',
           '- RF: 100 árvores, profundidade livre, folha mínima 2, sqrt, Gini, semente 42. Controle com balanced_subsample.',
           '- SVM linear: C=0,1, dual=False, tolerância 1e-4, limite de 100.000 iterações, conferindo convergência.',
           '- SVM RBF CPU e CUDA: C=10, tolerância 1e-3, max_iter=-1. O gamma numérico é calculado da matriz '
           'de treino de cada versão e enviado igualmente aos dois backends. Ambos recebem dados float64.',
           '- MLP pequena: (16,); MLP profunda: (64,32,16). ReLU e Adam por 120 épocas completas.',
           '- Rede PyTorch CUDA: (128,64,32,16), ReLU, dropout 0,15, BCE e Adam, retropropagação explícita '
           'por 120 épocas completas, semente 42 e algoritmos determinísticos. Não há parada antecipada.','',
           'SVM CUDA usa diretamente cuml.svm.SVC com arrays CuPy; não usa cuml.accel nem fallback CPU. '
           'Nesta execução, os dispositivos registrados foram '+', '.join(dispositivos)+'. '
           'As plataformas de cada backend estão registradas por ajuste. '
           'As versões efetivamente usadas, estados dos solvers e épocas estão em resultados.json. '
           'A instalação local de CUDA foi isolada em temp/.','',
           '## Resultados nas mesmas condições','',
           '| Modelo | Amostragem | F1-macro médio | Desvio | Precisão anomaly | Recall anomaly | Elegível |',
           '|---|---|---:|---:|---:|---:|---|']
    for r in df.itertuples():
        texto.append(f'| {NOMES[r.modelo]} | {r.preparo} | {r.f1_macro_media:.6f} | {r.f1_macro_desvio:.6f} | '
                     f'{r.precision_anomaly_media:.2%} | {r.recall_anomaly_media:.2%} | {r.elegivel} |')
    melhor=df[df.elegivel].iloc[0]
    texto+=['','A maior média elegível foi **'+NOMES[melhor.modelo]+' / '+melhor.preparo+'**, '
             f"F1-macro **{melhor.f1_macro_media:.6f} ± {melhor.f1_macro_desvio:.6f}**. "
             'A maior média não estabelece superioridade estatística nem garante o resultado do teste oficial.','',
             '## Métricas e limites','',
             'As tabelas por fold incluem precisão, recall e F1 de ambas as classes, TP, TN, FP, FN, '
             'taxas de falsos positivos/negativos, especificidade, valor preditivo negativo, ROC-AUC, '
             'average precision, MCC e acurácia balanceada. Matrizes somadas representam uma previsão '
             'externa por registro e configuração; F1 calculado da matriz somada difere da média dos folds.','',
             'CPU/CUDA podem produzir diferenças numéricas por usarem solvers diferentes. '
             'paridade_svm_cpu_cuda.csv compara as previsões das mesmas instâncias, parâmetros e matrizes. '
             'Iterações de otimizadores diferentes não são diretamente comparáveis a épocas das redes.','',
             'Os tempos são observacionais: CPU e GPU tiveram processos concorrentes, com uma thread '
             'numérica por processo e ajustes GPU serializados por lock. Transferência CUDA é registrada '
             'separadamente. Não são um benchmark de desempenho isolado. As perdas das redes são '
             'diagnósticos de cada implementação, não um critério para comparar arquiteturas.','',
             'As métricas desta população deduplicada não devem ser misturadas às da comparação antiga '
             'com 69.833 observações. Não houve treino final em toda a base, previsão do teste oficial, '
             'submissão ao Canvas ou adoção automática de um modelo final. Essas decisões continuam '
             'na etapa de fechamento da entrega. Dados por linha e modelos ficam em temp/, fora do Git.','']
    (saida/'diagnostico.md').write_text('\n'.join(texto),encoding='utf-8')
    return saida/'diagnostico.md'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destino',default='temp/comparacao_completa')
    p.add_argument('--saida',default='output/comparacao_completa');a=p.parse_args()
    print(gerar(a.destino,a.saida))
