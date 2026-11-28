"""Silhueta por origem treino/validacao: diagnostico, nao objetivo de selecao.

Nao usa teste_sem_rotulo.csv, nao muda os folds e nao ajusta classificadores.
Os dois rotulos da metrica sao as origens, nao as classes normal/anomaly.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, silhouette_samples, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from comparar_preprocessamento_ordenado import preparar_populacao
from dados_etapa2 import SEMENTE, carregar_treino, preparar_base
from preprocessamento_ordenado import ConfiguracaoOrdenada, PipelineOrdenado, contagens


def amostrar(y, tamanho, semente):
    """Amostra de cada origem preservando aproximadamente a proporcao de classes."""
    if tamanho >= len(y):
        return np.arange(len(y))
    divisor=StratifiedShuffleSplit(n_splits=1,train_size=tamanho,random_state=semente)
    return next(divisor.split(np.zeros(len(y)),y))[0]


def silhueta_origens(a,b,*,embaralhamentos=20,semente=SEMENTE):
    if min(len(a),len(b))<2 or a.shape[1]!=b.shape[1]:
        raise ValueError("Cada origem precisa de pelo menos duas linhas e dos mesmos atributos")
    if embaralhamentos<2:
        raise ValueError("Use pelo menos dois embaralhamentos de referencia")
    x=np.vstack((a,b))
    if not np.isfinite(x).all():
        raise ValueError("Matrizes contem valores nao finitos")
    origem=np.r_[np.zeros(len(a),dtype=int),np.ones(len(b),dtype=int)]
    distancias=pairwise_distances(x,metric="euclidean")
    np.fill_diagonal(distancias,0.)
    valores=silhouette_samples(distancias,origem,metric="precomputed")
    rng=np.random.default_rng(semente)
    referencia=[silhouette_score(distancias,rng.permutation(origem),metric="precomputed")
                for _ in range(embaralhamentos)]
    return {"silhueta_origem":float(valores.mean()),
            "silhueta_treino":float(valores[:len(a)].mean()),
            "silhueta_validacao":float(valores[len(a):].mean()),
            "origens_embaralhadas_media":float(np.mean(referencia)),
            "origens_embaralhadas_desvio":float(np.std(referencia,ddof=1)),
            "delta_referencia":float(valores.mean()-np.mean(referencia))}


def executar(caminho,saida,*,por_origem=500,repeticoes=3,embaralhamentos=20):
    if por_origem<20 or repeticoes<2:
        raise ValueError("Use pelo menos 20 pontos por origem e duas repeticoes")
    dados_oficiais=carregar_treino(caminho)
    dados,_=preparar_populacao(dados_oficiais,"slide")
    reps,grupos=preparar_base(dados)
    x,y=reps["C"],dados["class"].to_numpy()
    plano=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEMENTE).split(x,y,grupos))
    base=ConfiguracaoOrdenada("referencia",balanceamento="nenhum")
    configs=[base,replace(base,nome="pca60",reducao="pca60"),
             replace(base,nome="filtro60",reducao="filtro60")]
    linhas=[]
    for fold,(tr,va) in enumerate(plano,1):
        if set(grupos.iloc[tr]) & set(grupos.iloc[va]):
            raise AssertionError("Grupo compartilhado entre treino e validacao")
        for cfg in configs:
            with threadpool_limits(limits=1):
                pipeline=PipelineOrdenado(cfg)
                a,yy=pipeline.fit_resample(x.iloc[tr],y[tr])
                b=pipeline.transform(x.iloc[va])
                if len(a)!=len(tr) or len(b)!=len(va):
                    raise AssertionError("Diagnostico deve preceder alteracoes nas quantidades de linhas")
                for rep in range(repeticoes):
                    seed=SEMENTE+rep
                    ia=amostrar(yy,por_origem,seed)
                    ib=amostrar(y[va],por_origem,seed+100)
                    medida=silhueta_origens(a[ia],b[ib],embaralhamentos=embaralhamentos,semente=seed+1000)
                    linhas.append({"fold":fold,"representacao":cfg.nome,"repeticao":rep+1,
                                   "n_treino_amostra":len(ia),"n_validacao_amostra":len(ib),
                                   "anomalias_amostra_treino":contagens(yy[ia])["anomaly"],
                                   "anomalias_amostra_validacao":contagens(y[va][ib])["anomaly"],
                                   "atributos_saida":a.shape[1],**medida})
            print(f"fold={fold} representacao={cfg.nome}: diagnostico concluido",flush=True)
    df=pd.DataFrame(linhas)
    saida=Path(saida)
    saida.mkdir(parents=True,exist_ok=True)
    df.to_csv(saida/"silhueta_por_divisao.csv",index=False)
    resumo=df.groupby("representacao",sort=False).agg(
        silhueta_origem_media=("silhueta_origem","mean"),
        silhueta_origem_desvio=("silhueta_origem","std"),
        referencia_embaralhada_media=("origens_embaralhadas_media","mean"),
        delta_referencia_medio=("delta_referencia","mean"),
        avaliacoes=("fold","size")).reset_index()
    raiz=Path(__file__).resolve().parent
    tabela_f1=pd.read_csv(raiz/"output/preprocessamento_ordenado/comparacao.csv")
    mapeamento={"referencia":"rf_referencia","pca60":"rf_pca60","filtro60":"rf_filtro60"}
    resumo["f1_macro_rf_experimento_anterior"]=[float(tabela_f1.loc[
        (tabela_f1.protocolo=="slide")&(tabela_f1.configuracao==mapeamento[n]),"f1_macro_media"].iloc[0])
        for n in resumo.representacao]
    resumo.to_csv(saida/"resumo.csv",index=False)
    fontes=["diagnostico_divisoes_silhueta.py","dados_etapa2.py","preprocessamento_ordenado.py",
            "comparar_preprocessamento_ordenado.py","output/preprocessamento_ordenado/comparacao.csv"]
    manifesto={"tipo_dados":"official_training","rotulo_da_silhueta":"origem treino/validacao interna",
               "metrica_distancia":"euclidean","sha256_treino":sha256(Path(caminho).read_bytes()).hexdigest(),
               "registros_antes_deduplicacao":len(dados_oficiais),"registros_apos_deduplicacao":len(dados),
               "classes":contagens(y),"semente_folds":SEMENTE,"folds":5,"por_origem":por_origem,
               "repeticoes_amostragem":repeticoes,"embaralhamentos_por_amostra":embaralhamentos,
               "versoes":{n:version(n) for n in ("numpy","pandas","scipy","scikit-learn","imbalanced-learn")},
               "fontes_sha256":{n:sha256((raiz/n).read_bytes()).hexdigest() for n in fontes},
               "decidiu_pipeline_pela_silhueta":False,"usou_teste_oficial":False,
               "referencia_aleatoria":"Mesma matriz de distancias; permuta somente os rotulos de origem. "
                                      "Referencia descritiva, sem teste de hipotese ou limite universal."}
    (saida/"manifesto.json").write_text(json.dumps(manifesto,ensure_ascii=False,indent=2),encoding="utf-8")
    texto=["# Diagnóstico das divisões por silhueta", "",
           "Os dois grupos são **origem treino e origem validação interna**, não as classes normal/anomaly. "
           "Não foi executado K-means: a silhueta recebe diretamente esses dois rótulos de origem.","",
           "## Como interpretar", "",
           "Uma silhueta positiva alta representa conjuntos geometricamente separados na representação "
           "e distância escolhidas. Para uma divisão que pretende representar a mesma população, isso "
           "pode indicar diferença de distribuição, e não uma boa divisão. Valores próximos de zero "
           "são compatíveis com sobreposição; não comprovam equivalência, ausência de vazamento ou "
           "qualidade do classificador. Valores negativos também não significam automaticamente um split errado.","",
           "## Protocolo", "",
           f"Foram usadas as mesmas cinco divisões por grupos do estudo deduplicado ({len(dados):,} linhas), "
           f"com {por_origem} pontos de cada origem por amostra, três representações e {repeticoes} "
           "sementes de amostragem. As classes foram usadas somente para preservar suas proporções "
           "nas amostras e para ajustar ANOVA no treino. Os dois rótulos da silhueta são as origens.","",
           "Mediana, codificação, escala e PCA/ANOVA aprendem exclusivamente no treino do fold. "
           "O diagnóstico ocorre antes do balanceamento e sem remoção de linhas. O teste oficial "
           "sem rótulos não participa. Nenhum classificador novo foi treinado e nenhuma divisão, "
           "lista de atributos ou configuração final foi escolhida por estas silhuetas.","",
           "## Resultados", "",
           "| Representação | Silhueta por origem | Desvio entre amostras | Referência com origens embaralhadas | F1 da RF no estudo anterior |",
           "|---|---:|---:|---:|---:|"]
    for r in resumo.itertuples():
        texto.append(f"| {r.representacao} | {r.silhueta_origem_media:.6f} | {r.silhueta_origem_desvio:.6f} | "
                     f"{r.referencia_embaralhada_media:.6f} | {r.f1_macro_rf_experimento_anterior:.6f} |")
    texto += ["", "O desvio é descritivo: os folds e amostras se sobrepõem e não são repetições independentes. "
              "A referência embaralhada também não é um limiar universal. Os F1 foram recuperados do "
              "experimento anterior, com a mesma população, folds e representação; não foram recalculados "
              "ou usados para alterar os grupos neste diagnóstico.", "",
              "## Consequência para seleção de atributos", "",
              "Seleção de atributos é ajustada no treino; a validação e o teste recebem os mesmos atributos. "
              "Não se selecionam atributos separadamente no teste. Uma representação que reduz a silhueta "
              "entre origens não necessariamente melhora a discriminação de normal/anomaly. Remover "
              "informação útil pode tornar as origens menos distinguíveis e piorar a classificação.", "",
              "Para testar uma nova seleção, o critério principal continua sendo o F1-macro na validação "
              "interna, com avaliação externa por grupos. A silhueta por origem pode entrar como diagnóstico "
              "auxiliar. Não deve ser maximizada para escolher splits, nem usada para adaptar atributos "
              "com base no teste oficial. Não há garantia de ausência de diferenças em características "
              "que a distância euclidiana ou as pequenas amostras não capturaram.", ""]
    (saida/"diagnostico.md").write_text("\n".join(texto),encoding="utf-8")
    print(resumo.to_string(index=False))
    return df,resumo


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados",default="data/raw/treino.csv")
    parser.add_argument("--saida",default="output/diagnostico_divisoes")
    parser.add_argument("--por-origem",type=int,default=500)
    parser.add_argument("--repeticoes",type=int,default=3)
    parser.add_argument("--embaralhamentos",type=int,default=20)
    args=parser.parse_args()
    executar(args.dados,args.saida,por_origem=args.por_origem,repeticoes=args.repeticoes,
             embaralhamentos=args.embaralhamentos)
