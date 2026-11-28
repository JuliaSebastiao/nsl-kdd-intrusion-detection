"""Compara etapas dos slides por CV agrupada; nao le o teste oficial.

Hiperparametros fixados antes da execucao. Comparacao exploratoria, sem
validacao final independente. Checkpoints com previsoes ficam em temp/.
"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from dados_etapa2 import SEMENTE, carregar_treino, escolher_linhas, preparar_base
from preprocessamento_ordenado import ConfiguracaoOrdenada, ORDEM, PipelineOrdenado, contagens
from stage3_evaluation import Configuracao, calcular_metricas, criar_modelo, status_convergencia


def plano_experimentos():
    base = ConfiguracaoOrdenada("rf_referencia")
    configs = [base,
        replace(base, nome="rf_sem_balanceamento", balanceamento="nenhum"),
        replace(base, nome="rf_subamostragem", balanceamento="under_0_5"),
        replace(base, nome="rf_outliers_z3", outliers="zscore3"),
        replace(base, nome="rf_outliers_iqr", outliers="iqr1_5"),
        replace(base, nome="rf_intervalos_uniformes", discretizacao="uniforme5"),
        replace(base, nome="rf_intervalos_quantis", discretizacao="quantis5"),
        replace(base, nome="rf_codigos_inteiros", codificacao="inteiros"),
        replace(base, nome="rf_sem_escala", escala="nenhuma"),
        replace(base, nome="rf_minmax", escala="minmax"),
        replace(base, nome="rf_escala_robusta", escala="robusta"),
        replace(base, nome="rf_pca60", reducao="pca60"),
        replace(base, nome="rf_filtro60", reducao="filtro60"),
        replace(base, nome="rf_enn3", instancias="enn3"),
        replace(base, nome="rf_todas_etapas", outliers="zscore3", discretizacao="quantis5",
                reducao="pca60", instancias="enn3"),
    ]
    configs.extend(replace(base, nome=f"mlp_{escala}", modelo="mlp_pequena", escala=escala)
                   for escala in ("zscore", "minmax", "robusta", "nenhuma"))
    return configs


def preparar_populacao(dados, politica):
    """Duplicatas segundo as entradas C ja corrigidas + classe; conflitos ficam.

    O controle historico preserva a populacao antiga. O estudo do slide remove
    duplicatas antes dos folds; suas pontuacoes NAO sao pareadas com o controle.
    """
    x, _ = preparar_base(dados)
    chaves = x["C"].assign(rotulo=dados["class"].to_numpy())
    manter = ~chaves.duplicated().to_numpy() if politica == "slide" else np.ones(len(dados), bool)
    return dados.iloc[np.flatnonzero(manter)].reset_index(drop=True), np.flatnonzero(manter)


def hashes_fontes():
    raiz = Path(__file__).resolve().parent
    return {n: sha256((raiz/n).read_bytes()).hexdigest() for n in (
        "dados_etapa2.py", "tecnicas_etapa2.py", "stage3_evaluation.py",
        "preprocessamento_ordenado.py", "comparar_preprocessamento_ordenado.py")}


def criar_manifesto(caminho, dados, protocolo, configs, origens, divisoes):
    return {"formato": 1, "tipo_dados": "official_training",
            "sha256_dados": sha256(Path(caminho).read_bytes()).hexdigest(),
            "protocolo": protocolo, "registros": len(dados), "classes": contagens(dados["class"]),
            "linhas_oficiais": origens.tolist(), "fontes_sha256": hashes_fontes(),
            "configuracoes": [asdict(c) for c in configs], "ordem": list(ORDEM),
            "versoes": {n: version(n) for n in ("numpy", "pandas", "scipy", "scikit-learn",
                                                "imbalanced-learn", "joblib", "threadpoolctl")},
            "python": platform.python_version(), "semente": SEMENTE,
            "divisoes": [{"treino": t.tolist(), "validacao": v.tolist()} for t,v in divisoes],
            "metodo": "StratifiedGroupKFold, 5 folds, parametros fixados a priori",
            "limite": "Comparacao exploratoria sobre treino historicamente consultado; "
                      "a escolha por estas medias nao oferece teste final independente."}


def medir(x, y, treino, val, config, protocolo):
    if set(treino) & set(val):
        raise AssertionError("Treino e validacao se sobrepoem")
    indices = (escolher_linhas(x, y, treino, "sem_duplicatas")
               if protocolo == "historico" else treino)
    pipe = PipelineOrdenado(config)
    inicio = perf_counter()
    a, b = pipe.fit_resample(x.iloc[indices], y[indices])
    v = pipe.transform(x.iloc[val])
    segundos_preparo = perf_counter() - inicio
    if set(pipe.indices_origem_) & set(val):
        raise AssertionError("Pre-processamento incorporou linha de validacao ao treino")
    parametros = ({"n_estimators":100, "max_depth":None, "min_samples_leaf":2,
                   "class_weight":None, "max_features":"sqrt", "criterion":"gini"}
                  if config.modelo == "random_forest" else {"epocas":config.epocas})
    modelo = criar_modelo(Configuracao(config.nome, config.modelo, parametros))
    inicio = perf_counter()
    modelo.fit(a, b)
    segundos_modelo = perf_counter() - inicio
    estado, elegivel = status_convergencia(modelo, config.modelo)
    previsto = modelo.predict(v)
    return {"configuracao":asdict(config), "protocolo":protocolo,
            "status":estado, "elegivel":elegivel,
            "metricas":calcular_metricas(y[val], previsto),
            "indices_validacao":val.tolist(), "rotulos_reais":y[val].tolist(),
            "previsoes":previsto.tolist(), "auditoria":pipe.auditoria_, "avisos":pipe.avisos_,
            "linhas_ajuste":len(b), "colunas":a.shape[1],
            "epocas":getattr(modelo,"epocas_concluidas_",None),
            "segundos_preparo":segundos_preparo, "segundos_modelo":segundos_modelo}


def executar(caminho, destino, *, protocolos=("historico", "slide"), nomes=None):
    dados_oficiais = carregar_treino(caminho)
    destino = Path(destino)
    registros, manifestos = [], []
    for protocolo in protocolos:
        dados, origens = preparar_populacao(dados_oficiais, protocolo)
        representacoes, grupos = preparar_base(dados)
        x = representacoes["C"]
        y = dados["class"].to_numpy()
        divisoes = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE).split(x,y,grupos))
        configs = plano_experimentos()
        if protocolo == "historico":
            configs = [c for c in configs if c.nome in {"rf_referencia", "rf_sem_balanceamento"}]
        if nomes:
            configs = [c for c in configs if c.nome in nomes]
        if not configs:
            continue
        manifesto = criar_manifesto(caminho, dados, protocolo, configs, origens, divisoes)
        pasta = destino/protocolo
        pasta.mkdir(parents=True, exist_ok=True)
        mf = pasta/"manifesto.json"
        if mf.exists() and json.loads(mf.read_text(encoding="utf-8")) != manifesto:
            raise ValueError("Checkpoint incompativel: dados, codigo, ambiente ou plano mudaram")
        if not mf.exists():
            mf.write_text(json.dumps(manifesto,ensure_ascii=False,indent=2),encoding="utf-8")
        manifestos.append(manifesto)
        print(f"PROTOCOLO {protocolo}: {len(dados)} linhas; {contagens(y)}",flush=True)
        for fold,(tr,va) in enumerate(divisoes,1):
            if set(grupos.iloc[tr]) & set(grupos.iloc[va]):
                raise AssertionError("Grupo compartilhado entre treino e validacao")
            for config in configs:
                f = pasta/f"fold{fold}-{config.nome}.json"
                if f.exists():
                    r=json.loads(f.read_text(encoding="utf-8"))
                    if (r["indices_validacao"]!=va.tolist() or r["rotulos_reais"]!=y[va].tolist()
                        or r["configuracao"]!=asdict(config)
                        or calcular_metricas(r["rotulos_reais"],r["previsoes"])!=r["metricas"]):
                        raise ValueError("Checkpoint divergente dos indices, configuracao ou metricas")
                else:
                    with threadpool_limits(limits=1):
                        r=medir(x,y,tr,va,config,protocolo)
                    r["fold"]=fold
                    tmp=f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding="utf-8")
                    tmp.replace(f)
                registros.append(r)
                print(f"{protocolo} {fold}/5 {config.nome}: F1={r['metricas']['f1_macro']:.6f}; "
                      f"preparo={r['segundos_preparo']:.1f}s; modelo={r['segundos_modelo']:.1f}s",flush=True)
    return manifestos,registros


def salvar_resumos(manifestos, registros, saida):
    saida=Path(saida)
    saida.mkdir(parents=True,exist_ok=True)
    linhas,auditorias=[],[]
    for r in registros:
        m=r["metricas"]
        tn,fp=m["matriz"][0];fn,tp=m["matriz"][1]
        linhas.append({"protocolo":r["protocolo"],"configuracao":r["configuracao"]["nome"],
                       "fold":r["fold"],"elegivel":r["elegivel"],"f1_macro":m["f1_macro"],
                       "acuracia":m["acuracia"],"precisao_anomaly":m["por_classe"]["anomaly"]["precision"],
                       "recall_anomaly":m["por_classe"]["anomaly"]["recall"],
                       "f1_anomaly":m["por_classe"]["anomaly"]["f1-score"],
                       "tn":tn,"fp":fp,"fn":fn,"tp":tp,"linhas_ajuste":r["linhas_ajuste"],
                       "linhas_validacao":len(r["indices_validacao"]),"colunas":r["colunas"],
                       "epocas":r["epocas"],"segundos_preparo":r["segundos_preparo"],
                       "segundos_modelo":r["segundos_modelo"]})
        for etapa in r["auditoria"]:
            auditorias.append({"protocolo":r["protocolo"],"configuracao":r["configuracao"]["nome"],
                               "fold":r["fold"],**etapa})
    df=pd.DataFrame(linhas)
    resumo=[]
    for (protocolo,nome),g in df.groupby(["protocolo","configuracao"],sort=False):
        if len(g)!=5 or g.fold.nunique()!=5 or not g.elegivel.all():
            raise ValueError(f"Comparacao incompleta ou inelegivel: {protocolo}/{nome}")
        esperado=next(m["registros"] for m in manifestos if m["protocolo"]==protocolo)
        if g.linhas_validacao.sum()!=esperado:
            raise AssertionError("Populacao de validacao incompleta")
        cobertura=[i for r in registros if r["protocolo"]==protocolo
                   and r["configuracao"]["nome"]==nome for i in r["indices_validacao"]]
        if sorted(cobertura)!=list(range(esperado)):
            raise AssertionError("Linhas externas ausentes ou repetidas")
        row={"protocolo":protocolo,"configuracao":nome,"divisoes":len(g)}
        for metrica in ("f1_macro","acuracia","precisao_anomaly","recall_anomaly","f1_anomaly",
                        "linhas_ajuste","colunas","segundos_preparo","segundos_modelo"):
            row[metrica+"_media"]=float(g[metrica].mean())
            row[metrica+"_desvio"]=float(g[metrica].std(ddof=1))
        row.update({col+"_total":int(g[col].sum()) for col in ("tn","fp","fn","tp")})
        referencia="mlp_zscore" if nome.startswith("mlp_") else "rf_referencia"
        base=df[(df.protocolo==protocolo)&(df.configuracao==referencia)].set_index("fold")
        if len(base)==5:
            dif=g.set_index("fold").f1_macro-base.f1_macro
            row["delta_f1_referencia"]=float(dif.mean())
            row["folds_melhores"]=int((dif>1e-12).sum())
        resumo.append(row)
    tabela=pd.DataFrame(resumo).sort_values(["protocolo","f1_macro_media"],ascending=[True,False])
    df.to_csv(saida/"resultados_por_divisao.csv",index=False)
    tabela.to_csv(saida/"comparacao.csv",index=False)
    publico=[{k:v for k,v in m.items() if k not in ("linhas_oficiais","divisoes")} for m in manifestos]
    (saida/"resultados.json").write_text(json.dumps(
        {"manifestos":publico,"resumos":resumo,"auditoria_etapas":auditorias,
         "avisos":[{"protocolo":r["protocolo"],"configuracao":r["configuracao"]["nome"],
                    "fold":r["fold"],"mensagens":r["avisos"]} for r in registros if r["avisos"]]},
        ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(tabela[["protocolo","configuracao","f1_macro_media","recall_anomaly_media"]].to_string(index=False))
    return df,tabela


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados",default="data/raw/treino.csv")
    parser.add_argument("--destino",default="temp/estudo_ordem")
    parser.add_argument("--saida",default="output/preprocessamento_ordenado")
    args=parser.parse_args()
    manifestos,registros=executar(args.dados,args.destino)
    salvar_resumos(manifestos,registros,args.saida)


if __name__=="__main__":
    main()
