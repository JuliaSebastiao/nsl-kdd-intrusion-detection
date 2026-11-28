"""Comparacao fixa de todos os modelos no protocolo ordenado da professora.

Somente treino.csv; mesmas cinco divisoes e matrizes por preparacao. Prepara
assets privados reutilizados pelos backends CPU, PyTorch CUDA e cuML CUDA.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version,PackageNotFoundError
import json,os,platform,warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (average_precision_score,balanced_accuracy_score,
                             matthews_corrcoef,roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC,SVC
from threadpoolctl import threadpool_limits

from comparar_preprocessamento_ordenado import preparar_populacao
from dados_etapa2 import SEMENTE,carregar_treino,preparar_base
from preprocessamento_ordenado import ConfiguracaoOrdenada,PipelineOrdenado,ORDEM,contagens
from recursos_comparacao_gpu import reservar_gpu
from stage3_evaluation import _MLPExistente,calcular_metricas

MODELOS=("rf","rf_pesos","svm_linear","svm_rbf_cpu","svm_rbf_cuda",
         "mlp_pequena","mlp_profunda","pytorch_cuda")
PREPAROS=("sem","over")
FONTES=("comparacao_completa_modelos.py","svm_cuda_comparacao_completa.py",
        "rede_profunda_comparacao.py","recursos_comparacao_gpu.py",
        "dados_etapa2.py","preprocessamento_ordenado.py",
        "comparar_preprocessamento_ordenado.py","stage3_evaluation.py","tecnicas_etapa2.py")

def digest(path):return sha256(Path(path).read_bytes()).hexdigest()

def versoes():
    r={}
    for n in ("numpy","pandas","scipy","scikit-learn","imbalanced-learn","torch"):
        try:r[n]=version(n)
        except PackageNotFoundError:r[n]=None
    return r

def configuracao_modelo(nome,gamma):
    if nome.startswith("rf"):
        return {"n_estimators":100,"max_depth":None,"min_samples_leaf":2,
                "max_features":"sqrt","criterion":"gini","random_state":SEMENTE,
                "n_jobs":1,"class_weight":"balanced_subsample" if nome=="rf_pesos" else None}
    if nome=="svm_linear":return {"C":.1,"dual":False,"tol":.0001,"max_iter":100000,"random_state":SEMENTE}
    if nome.startswith("svm_rbf"):
        return {"C":10.,"kernel":"rbf","gamma":gamma,"tol":.001,"max_iter":-1,"cache_size":512}
    return {"epocas":120,"camadas":[16] if nome=="mlp_pequena" else
            [64,32,16] if nome=="mlp_profunda" else [128,64,32,16],
            "ativacao":"relu","otimizador":"adam","learning_rate":.001,"lote":512,
            "dropout":.15 if nome=="pytorch_cuda" else 0.,"semente":SEMENTE}

def estado_transformador(p):
    return repr((p.imputador_num_.statistics_.tolist(),p.imputador_cat_.statistics_.tolist(),
                 [c.tolist() for c in p.codificador_.categories_],p.normalizador_.mean_.tolist(),
                 p.normalizador_.scale_.tolist()))

def preparar(caminho,destino):
    destino=Path(destino);destino.mkdir(parents=True,exist_ok=True)
    raiz=Path(__file__).resolve().parent
    identidade={"sha256_dados":digest(caminho),"fontes_sha256":{f:digest(raiz/f) for f in FONTES},
                "versoes_preparo":{k:v for k,v in versoes().items() if k!="torch"},
                "python_preparo":platform.python_version()}
    mf=destino/"manifesto.json"
    if mf.exists():
        anterior=json.loads(mf.read_text(encoding="utf-8"))
        if any(anterior[k]!=v for k,v in identidade.items()):raise ValueError("Assets incompativeis: dados/fontes/ambiente mudaram")
        for a in anterior["assets"]:
            if digest(destino/a["arquivo"])!=a["sha256"]:raise ValueError("Asset alterado")
        return anterior
    dados,origens=preparar_populacao(carregar_treino(caminho),"slide")
    reps,grupos=preparar_base(dados)
    x,y=reps["C"],dados["class"].to_numpy()
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEMENTE).split(x,y,grupos))
    if sorted(np.concatenate([v for _,v in folds]).tolist())!=list(range(len(dados))):
        raise AssertionError("Cobertura dos folds incompleta")
    assets=[]
    for fold,(tr,va) in enumerate(folds,1):
        if set(grupos.iloc[tr])&set(grupos.iloc[va]):raise AssertionError("Grupos cruzados")
        for preparo in PREPAROS:
            cfg=ConfiguracaoOrdenada("comum",balanceamento="over_0_5" if preparo=="over" else "nenhum")
            p=PipelineOrdenado(cfg)
            inicio=perf_counter()
            with threadpool_limits(limits=1):
                a,ya=p.fit_resample(x.iloc[tr],y[tr])
                estado=estado_transformador(p)
                b=p.transform(x.iloc[va])
            if estado_transformador(p)!=estado:raise AssertionError("Validacao alterou parametros ajustados")
            if len(b)!=len(va) or set(p.indices_origem_)&set(va):raise AssertionError("Validacao contaminada/removida")
            variancia=float(a.var())
            gamma=float(1/(a.shape[1]*variancia)) if variancia else 1.
            nome=f"fold{fold}_{preparo}.npz"
            # Codificacao alfabetica: 0=anomaly, 1=normal, igual a classes_ do sklearn.
            np.savez_compressed(destino/nome,x_train=a,x_val=b,
                y_train=(ya=="normal").astype(np.int32),y_val=(y[va]=="normal").astype(np.int32),
                indices_val=va,origens_val=origens[va])
            assets.append({"fold":fold,"preparo":preparo,"arquivo":nome,"sha256":digest(destino/nome),
                           "linhas_treino":len(ya),"linhas_validacao":len(va),"atributos":a.shape[1],
                           "classes_treino":contagens(ya),"classes_validacao":contagens(y[va]),
                           "gamma":gamma,"segundos_preparo":perf_counter()-inicio,
                           "configuracao_preparo":asdict(cfg),"auditoria_treino":p.auditoria_,
                           "validacao":{"fit":False,"linhas_preservadas":True,"indices_preservados":True,
                                         "parametros_inalterados":True,"balanceada":False,
                                         "ordem":["imputacao","discretizacao","codificacao","normalizacao","reducao_atributos"]}})
            print("ASSET",fold,preparo,len(ya),len(va),flush=True)
    manifesto={**identidade,"registros":len(dados),"classes":contagens(y),"semente":SEMENTE,
               "protocolos":"cinco folds agrupados; candidatas fixadas antes dos resultados",
               "codigo_classes":{"0":"anomaly","1":"normal"},"modelos":list(MODELOS),
               "ordem_treino":list(ORDEM),"assets":assets,"ajustes_planejados":75,
               "limite":"Validacao exploratoria no treino ja consultado; nao e teste final independente."}
    mf.write_text(json.dumps(manifesto,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifesto

def id_job(modelo,asset):return f"{modelo}_{asset['preparo']}_fold{asset['fold']}"

def criar_modelo(nome,gamma):
    params=configuracao_modelo(nome,gamma)
    if nome.startswith("rf"):return RandomForestClassifier(**params)
    if nome=="svm_linear":return LinearSVC(**params)
    if nome=="svm_rbf_cpu":return SVC(**params)
    if nome.startswith("mlp_"):return _MLPExistente(tuple(params["camadas"]),120)
    if nome=="pytorch_cuda":
        from rede_profunda_comparacao import RedeProfundaCUDA
        return RedeProfundaCUDA(120)
    raise ValueError("Backend cuML deve ser executado pelo worker CUDA direto")

def escore(modelo,nome,x):
    if nome=="pytorch_cuda":return modelo.escore_anomalia(x)
    if nome.startswith("mlp_"):return modelo.modelo.predict_proba(x.astype(np.float32))[:,1]
    if nome.startswith("svm"):
        valor=modelo.decision_function(x)
        return valor if modelo.classes_[1]=="anomaly" else -valor
    return modelo.predict_proba(x)[:,list(modelo.classes_).index("anomaly")]

def executar_worker(destino,modelos,folds):
    destino=Path(destino)
    manifesto=json.loads((destino/"manifesto.json").read_text(encoding="utf-8"))
    resultados=destino/"resultados";resultados.mkdir(exist_ok=True)
    for a in manifesto["assets"]:
        if a["fold"] not in folds:continue
        for nome in modelos:
            if nome=="rf_pesos" and a["preparo"]!="sem":continue
            job=id_job(nome,a);arquivo=resultados/(job+".json")
            if arquivo.exists():
                r=json.loads(arquivo.read_text(encoding="utf-8"))
                if r["asset_sha256"]!=a["sha256"] or r["parametros"]!=configuracao_modelo(nome,a["gamma"]):
                    raise ValueError("Resultado cacheado incompativel")
                print("CACHE",job,flush=True);continue
            if digest(destino/a["arquivo"])!=a["sha256"]:raise ValueError("Asset alterado")
            dados=np.load(destino/a["arquivo"],allow_pickle=False)
            x,y,v=dados["x_train"],np.where(dados["y_train"]==0,"anomaly","normal"),dados["x_val"]
            def ajustar():
                modelo=criar_modelo(nome,a["gamma"])
                with warnings.catch_warnings(record=True) as avisos:
                    warnings.simplefilter("always")
                    inicio=perf_counter();modelo.fit(x,y)
                    if nome=="pytorch_cuda":
                        import torch
                        torch.cuda.synchronize()
                    ajuste=perf_counter()-inicio
                inicio=perf_counter();pred=modelo.predict(v);score=escore(modelo,nome,v)
                if nome=="pytorch_cuda":torch.cuda.synchronize()
                previsao=perf_counter()-inicio
                iteracoes=getattr(modelo,"n_iter_",None)
                epocas=getattr(modelo,"epocas_concluidas_",None)
                status=getattr(modelo,"fit_status_",None)
                elegivel=(status==0 if nome=="svm_rbf_cpu" else
                          int(iteracoes)<100000 if nome=="svm_linear" else
                          epocas==120 if nome.startswith("mlp_") or nome=="pytorch_cuda" else
                          len(modelo.estimators_)==100)
                perdas=getattr(modelo,"loss_curve_",getattr(getattr(modelo,"modelo",None),"loss_curve_",[]))
                if not np.isfinite(score).all():raise ValueError("Escores nao finitos")
                r={"job":job,"modelo":nome,"preparo":a["preparo"],"fold":a["fold"],
                   "asset_sha256":a["sha256"],"parametros":configuracao_modelo(nome,a["gamma"]),
                   "backend":"pytorch_cuda" if nome=="pytorch_cuda" else "sklearn_cpu",
                   "versoes":versoes(),"python":platform.python_version(),"plataforma":platform.platform(),
                   "pred_codigos":(np.asarray(pred)=="normal").astype(int).tolist(),
                   "escores_anomalia":np.asarray(score,dtype=float).tolist(),
                   "segundos_ajuste":ajuste,"segundos_previsao":previsao,"elegivel":bool(elegivel),
                   "iteracoes":np.asarray(iteracoes).tolist() if iteracoes is not None else None,
                   "fit_status":int(status) if status is not None else None,"epocas":epocas,
                   "perdas":[float(f) for f in perdas],"avisos":[str(w.message) for w in avisos],
                   "gpu":getattr(modelo,"gpu_",None),"memoria_gpu_pico":getattr(modelo,"memoria_gpu_pico_",None)}
                return r
            with threadpool_limits(limits=1):
                if nome=="pytorch_cuda":
                    with reservar_gpu(destino,job):
                        r=ajustar()
                        import gc,torch
                        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
                else:r=ajustar()
            tmp=arquivo.with_suffix(".tmp")
            tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding="utf-8")
            tmp.replace(arquivo)
            print("AJUSTE",job,f"{r['segundos_ajuste']:.1f}s",flush=True)

def metricas_completas(y,pred,score):
    reais=np.where(y==0,"anomaly","normal");prev=np.where(pred==0,"anomaly","normal")
    m=calcular_metricas(reais,prev)
    tn,fp=m["matriz"][0];fn,tp=m["matriz"][1]
    return {**{k:m[k] for k in ("f1_macro","acuracia","precisao_macro","recall_macro")},
            **{f"{k}_{c}":m["por_classe"][c][k] for c in ("normal","anomaly")
               for k in ("precision","recall","f1-score","support")},
            "tn":tn,"fp":fp,"fn":fn,"tp":tp,"taxa_falso_positivo":fp/(tn+fp),
            "taxa_falso_negativo":fn/(fn+tp),"especificidade":tn/(tn+fp),
            "valor_preditivo_negativo":tn/(tn+fn) if tn+fn else 0.,
            "roc_auc":float(roc_auc_score(y==0,score)),
            "average_precision":float(average_precision_score(y==0,score)),
            "mcc":float(matthews_corrcoef(y,pred)),
            "acuracia_balanceada":float(balanced_accuracy_score(y,pred))}

def resumir(destino,saida):
    destino=Path(destino);saida=Path(saida);saida.mkdir(parents=True,exist_ok=True)
    mf=json.loads((destino/"manifesto.json").read_text(encoding="utf-8"))
    for prep in PREPAROS:
        cobertura=[i for a in mf["assets"] if a["preparo"]==prep
                   for i in np.load(destino/a["arquivo"],allow_pickle=False)["indices_val"].tolist()]
        if sorted(cobertura)!=list(range(mf["registros"])):raise ValueError("Indices de validacao ausentes/repetidos")
    linhas=[];registros=[]
    for a in mf["assets"]:
        d=np.load(destino/a["arquivo"],allow_pickle=False)
        for nome in MODELOS:
            if nome=="rf_pesos" and a["preparo"]!="sem":continue
            f=destino/"resultados"/(id_job(nome,a)+".json")
            if not f.exists():raise ValueError(f"Ajuste pendente: {f.name}")
            r=json.loads(f.read_text(encoding="utf-8"))
            if r["asset_sha256"]!=a["sha256"]:raise ValueError("Resultado de outra matriz")
            pred=np.asarray(r["pred_codigos"]);score=np.asarray(r["escores_anomalia"])
            if pred.shape!=d["y_val"].shape or score.shape!=pred.shape or not set(pred).issubset({0,1}):
                raise ValueError("Predicoes invalidas")
            met=metricas_completas(d["y_val"],pred,score)
            linhas.append({"modelo":nome,"preparo":a["preparo"],"fold":a["fold"],"backend":r["backend"],
                           "elegivel":r["elegivel"],"epocas":r["epocas"],"iteracoes":str(r["iteracoes"]),
                           "segundos_ajuste":r["segundos_ajuste"],"segundos_previsao":r["segundos_previsao"],**met})
            registros.append({k:v for k,v in r.items() if k not in ("pred_codigos","escores_anomalia")})
    df=pd.DataFrame(linhas);resumos=[]
    for (nome,prep),g in df.groupby(["modelo","preparo"],sort=False):
        if len(g)!=5 or g.fold.nunique()!=5:raise ValueError("Comparacao incompleta")
        total=int((g.support_normal+g.support_anomaly).sum())
        if total!=mf["registros"]:raise ValueError("Validacao incompleta")
        row={"modelo":nome,"preparo":prep,"elegivel":bool(g.elegivel.all()),"divisoes":5}
        for c in ("f1_macro","precision_anomaly","recall_anomaly","f1-score_anomaly","roc_auc",
                  "average_precision","mcc","acuracia","acuracia_balanceada","segundos_ajuste"):
            row[c+"_media"]=float(g[c].mean());row[c+"_desvio"]=float(g[c].std(ddof=1))
        row.update({c+"_total":int(g[c].sum()) for c in ("tn","fp","fn","tp")})
        resumos.append(row)
    resumo=pd.DataFrame(resumos).sort_values("f1_macro_media",ascending=False)
    df.to_csv(saida/"resultados_por_divisao.csv",index=False)
    resumo.to_csv(saida/"comparacao_modelos.csv",index=False)
    publico={k:v for k,v in mf.items() if k!="assets"}
    publico["assets"]=[{k:v for k,v in a.items() if k!="arquivo"} for a in mf["assets"]]
    (saida/"resultados.json").write_text(json.dumps({"protocolo":publico,"resumos":resumos,
        "execucoes":registros},ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(resumo[["modelo","preparo","elegivel","f1_macro_media","recall_anomaly_media"]].to_string(index=False))
    return df,resumo

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados",default="data/raw/treino.csv")
    p.add_argument("--destino",default="temp/comparacao_completa")
    p.add_argument("--saida",default="output/comparacao_completa")
    p.add_argument("--acao",choices=("preparar","worker","resumir"),required=True)
    p.add_argument("--modelos",nargs="+",choices=MODELOS,default=["rf"])
    p.add_argument("--folds",nargs="+",type=int,default=[1,2,3,4,5])
    a=p.parse_args()
    if a.acao=="preparar":preparar(a.dados,a.destino)
    elif a.acao=="worker":executar_worker(a.destino,a.modelos,a.folds)
    else:resumir(a.destino,a.saida)
