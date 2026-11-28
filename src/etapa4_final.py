"""Escolha aprovada: RF com oversampling; teste oficial só recebe transform.

Explicabilidade é estimada nos folds internos do treino, antes da inferência
final. Não utiliza rótulos, métricas ou seleção de atributos do teste oficial.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from comparacao_completa_modelos import configuracao_modelo, estado_transformador, versoes
from comparar_preprocessamento_ordenado import preparar_populacao
from dados_etapa2 import carregar_treino, preparar_base, SEMENTE
from preprocessamento_ordenado import ConfiguracaoOrdenada, PipelineOrdenado, contagens

CONFIG = ConfiguracaoOrdenada('rf_final_aprovada', balanceamento='over_0_5')
PARAMETROS = configuracao_modelo('rf', 1.)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def identidade(treino):
    raiz=Path(__file__).resolve().parent
    fontes=('etapa4_final.py','comparacao_completa_modelos.py','dados_etapa2.py',
            'preprocessamento_ordenado.py','comparar_preprocessamento_ordenado.py',
            'stage3_evaluation.py','tecnicas_etapa2.py')
    return dict(sha256_treino=digest(treino),fontes_sha256={n:digest(raiz/n) for n in fontes},
                configuracao=asdict(CONFIG),parametros=PARAMETROS,versoes=versoes(),
                python=platform.python_version())


def validar_ids(ids):
    if ids.isna().any() or ids.astype('string').str.strip().eq('').any() or ids.duplicated().any():
        raise ValueError('IDs ausentes, vazios ou repetidos')


def entradas_teste(teste, colunas_treino):
    if 'class' in teste or 'id' not in teste:
        raise ValueError('O teste deve ter id e não deve conter class')
    validar_ids(teste['id'])
    colunas=[c for c in colunas_treino if c!='class']
    if set(teste.columns)-{'id'}!=set(colunas):
        raise ValueError('Atributos do teste diferentes do esquema de treino')
    x=teste[colunas].copy()
    # A interface compartilhada descarta class antes de qualquer operação.
    # Aqui ela fica ausente: não há rótulos artificiais nem inferidos para preparar X.
    x['class']=pd.Series(pd.NA,index=x.index,dtype='string')
    return preparar_base(x)[0]['C']


def validar_submissao(submissao, ids):
    if list(submissao.columns)!=['id','class_prevista']:
        raise ValueError('Cabeçalho diferente do exigido')
    validar_ids(submissao['id'])
    if not submissao['id'].astype('string').reset_index(drop=True).equals(ids.astype('string').reset_index(drop=True)):
        raise ValueError('IDs ou ordem diferentes do teste oficial')
    if submissao.isna().any().any() or not set(submissao.class_prevista).issubset({'normal','anomaly'}):
        raise ValueError('Classes previstas inválidas ou ausentes')


def grupos_atributos(p):
    """Agrupa todas as dummies da mesma coluna para permutá-las juntas."""
    if p.config.discretizacao!='nenhuma' or p.redutor_ is not None:
        raise ValueError('Mapeamento desta explicação requer a configuração final aprovada')
    grupos={c:[i] for i,c in enumerate(p.numericas_)}
    pos=len(p.numericas_)
    for nome,categorias in zip(p.categoricas_,p.codificador_.categories_):
        grupos[nome]=list(range(pos,pos+len(categorias)));pos+=len(categorias)
    if sorted(i for v in grupos.values() for i in v)!=list(range(p.n_features_out_)):
        raise AssertionError('Mapeamento incompleto dos atributos codificados')
    return grupos


def permutar_grupo(x, colunas, ordem):
    copia=x.copy()
    copia[:,colunas]=x[np.asarray(ordem)[:,None],np.asarray(colunas)[None,:]]
    return copia


def explicar(treino,destino,saida,repeticoes=3):
    destino,saida=Path(destino),Path(saida)
    pasta=destino/'explicabilidade';pasta.mkdir(parents=True,exist_ok=True)
    saida.mkdir(parents=True,exist_ok=True)
    ident={**identidade(treino),'repeticoes':repeticoes,'semente_permutacao':SEMENTE,
           'metodo':'permutacao conjunta das dummies por atributo original na validacao; cinco folds'}
    dados,_=preparar_populacao(carregar_treino(treino),'slide')
    reps,grupos=preparar_base(dados);x,y=reps['C'],dados['class'].to_numpy()
    folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEMENTE).split(x,y,grupos)
    registros=[]
    for fold,(tr,va) in enumerate(folds,1):
        cache=pasta/f'fold{fold}.json'
        if cache.exists():
            r=json.loads(cache.read_text(encoding='utf-8'))
            if r['identidade']!=ident:raise ValueError('Cache de explicação incompatível; use outro destino')
            registros.extend(r['registros']);print('EXPLICACAO_CACHE',fold,flush=True);continue
        if set(grupos.iloc[tr])&set(grupos.iloc[va]):raise AssertionError('Grupos cruzados')
        with threadpool_limits(limits=1):
            p=PipelineOrdenado(CONFIG);a,ya=p.fit_resample(x.iloc[tr],y[tr]);estado=estado_transformador(p)
            b=p.transform(x.iloc[va]);modelo=RandomForestClassifier(**PARAMETROS).fit(a,ya)
            pred=modelo.predict(b);base=float(f1_score(y[va],pred,average='macro'))
            raiz=Path(__file__).resolve().parent
            if raiz.name=='src':raiz=raiz.parent
            referencia=raiz/'output/comparacao_completa/resultados_por_divisao.csv'
            if referencia.exists():
                tabela=pd.read_csv(referencia)
                esperado=float(tabela[(tabela.modelo=='rf')&(tabela.preparo=='over')&(tabela.fold==fold)].iloc[0].f1_macro)
                if abs(base-esperado)>1e-10:raise AssertionError('RF do fold não reproduz a comparação')
            itens=[];rng=np.random.default_rng(SEMENTE+fold)
            for atributo,cols in grupos_atributos(p).items():
                for repeticao in range(1,repeticoes+1):
                    alterado=permutar_grupo(b,cols,rng.permutation(len(b)))
                    score=float(f1_score(y[va],modelo.predict(alterado),average='macro'))
                    itens.append(dict(fold=fold,atributo=atributo,repeticao=repeticao,
                                      f1_base=base,f1_permutado=score,queda_f1=base-score))
            if estado_transformador(p)!=estado or len(b)!=len(va):raise AssertionError('Validação alterou o ajuste')
        r=dict(identidade=ident,registros=itens)
        cache.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
        registros.extend(itens);print('EXPLICACAO_FOLD',fold,'F1',base,flush=True)
    df=pd.DataFrame(registros)
    resumo=df.groupby('atributo').queda_f1.agg(['mean','std','count']).reset_index()
    resumo.columns=['atributo','queda_f1_media','queda_f1_desvio','avaliacoes']
    resumo=resumo.sort_values('queda_f1_media',ascending=False)
    if len(df)!=40*5*repeticoes or not (resumo.avaliacoes==5*repeticoes).all():
        raise AssertionError('Explicação incompleta')
    df.to_csv(saida/'permutacao_por_fold.csv',index=False)
    resumo.to_csv(saida/'importancia_permutacao.csv',index=False)
    (saida/'manifesto_explicabilidade.json').write_text(json.dumps({**ident,'folds':5,'atributos':40,
        'avaliacoes':len(df),'usa_teste_oficial':False,'redefine_atributos':False,
        'limite':'Importância específica do modelo; correlação pode diluir efeitos; não é causal. '
                 'Folds e repetições são dependentes; desvio é descritivo.'},ensure_ascii=False,indent=2),encoding='utf-8')
    return resumo


def treinar_final(treino,teste,modelo_submissao,destino,saida,arquivo):
    destino,saida,arquivo=Path(destino),Path(saida),Path(arquivo)
    destino.mkdir(parents=True,exist_ok=True);saida.mkdir(parents=True,exist_ok=True)
    arquivo.parent.mkdir(parents=True,exist_ok=True)
    original=carregar_treino(treino)
    dados,_=preparar_populacao(original,'slide');x=preparar_base(dados)[0]['C'];y=dados['class'].to_numpy()
    inicio=perf_counter()
    with threadpool_limits(limits=1):
        p=PipelineOrdenado(CONFIG);a,ya=p.fit_resample(x,y)
        rf=RandomForestClassifier(**PARAMETROS).fit(a,ya)
        if len(rf.estimators_)!=100:raise AssertionError('Treino RF incompleto')
        # Apenas depois de fixar e ajustar o pipeline, lê os atributos de teste.
        dados_teste=pd.read_csv(teste,dtype={'id':'string'})
        template=pd.read_csv(modelo_submissao,dtype={'id':'string'})
        if list(template.columns)!=['id','class_prevista']:raise ValueError('Modelo de submissão inválido')
        validar_ids(template['id'])
        if not template['id'].equals(dados_teste['id']):raise ValueError('IDs do modelo e teste divergentes')
        estado=estado_transformador(p)
        xt=entradas_teste(dados_teste,original.columns);v=p.transform(xt)
        if estado_transformador(p)!=estado or len(v)!=len(dados_teste):raise AssertionError('Teste reajustou o pipeline')
        pred=rf.predict(v)
    submissao=pd.DataFrame({'id':dados_teste['id'],'class_prevista':pred})
    validar_submissao(submissao,dados_teste['id'])
    submissao.to_csv(arquivo,index=False,encoding='utf-8',lineterminator='\n')
    relido=pd.read_csv(arquivo,dtype={'id':'string'})
    validar_submissao(relido,dados_teste['id'])
    joblib.dump({'preprocessamento':p,'classificador':rf},destino/'modelo_final.joblib')
    importancia=[dict(atributo=c,importancia_mdi=float(rf.feature_importances_[cols].sum()))
                 for c,cols in grupos_atributos(p).items()]
    pd.DataFrame(importancia).sort_values('importancia_mdi',ascending=False).to_csv(saida/'importancia_mdi.csv',index=False)
    registro={**identidade(treino),'sha256_teste':digest(teste),'sha256_modelo_submissao':digest(modelo_submissao),
        'linhas_treino_original':len(original),'linhas_treino_deduplicado':len(dados),
        'classes_antes_balanceamento':contagens(y),'linhas_apos_balanceamento':len(ya),
        'classes_apos_balanceamento':contagens(ya),'atributos_originais':x.shape[1],
        'atributos_codificados':a.shape[1],'auditoria_treino':p.auditoria_,
        'teste':dict(linhas=len(dados_teste),fit=False,linhas_preservadas=True,ids_preservados=True,
                     parametros_inalterados=True,balanceado=False,rotulos_disponiveis=False),
        'submissao':dict(arquivo=arquivo.name,linhas=len(submissao),colunas=list(submissao.columns),
                        classes_previstas=contagens(pred),sha256=digest(arquivo)),
        'segundos_execucao':perf_counter()-inicio,
        'metricas_teste_oficial':None,'nota':'As métricas do teste oficial dependem do gabarito da professora.'}
    (saida/'manifesto_final.json').write_text(json.dumps(registro,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SUBMISSAO_GERADA',arquivo,'SHA256',digest(arquivo),flush=True)
    return registro


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--treino',required=True);p.add_argument('--teste');p.add_argument('--modelo-submissao')
    p.add_argument('--destino',default='temp/etapa4');p.add_argument('--saida',default='output/etapa4')
    p.add_argument('--arquivo',default='entrega/etapa4/submissao_3.csv')
    p.add_argument('--acao',choices=['explicar','final'],required=True)
    a=p.parse_args()
    if a.acao=='explicar':explicar(a.treino,a.destino,a.saida)
    else:treinar_final(a.treino,a.teste,a.modelo_submissao,a.destino,a.saida,a.arquivo)
