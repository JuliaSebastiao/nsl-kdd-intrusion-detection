"""Worker cuML nativo: RBF em CUDA, sem fallback para CPU e sem ajustar preparo.

Pode ser executado no Linux/Colab ou no Ubuntu WSL2. Consome exatamente os
assets numericos preparados pelo mesmo pipeline usado pelos modelos CPU.
"""
import argparse,gc,json,platform,warnings
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from recursos_comparacao_gpu import reservar_gpu

def executar(destino,folds):
    import cupy as cp
    import cuml
    from cuml.svm import SVC
    if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError("GPU CUDA obrigatoria")
    destino=Path(destino)
    mf=json.loads((destino/"manifesto.json").read_text(encoding="utf-8"))
    pasta=destino/"resultados";pasta.mkdir(exist_ok=True)
    for a in mf["assets"]:
        if a["fold"] not in folds:continue
        job=f"svm_rbf_cuda_{a['preparo']}_fold{a['fold']}"
        arquivo=pasta/(job+".json")
        params={"C":10.,"kernel":"rbf","gamma":a["gamma"],"tol":.001,"max_iter":-1,"cache_size":512}
        if arquivo.exists():
            anterior=json.loads(arquivo.read_text(encoding="utf-8"))
            if anterior["asset_sha256"]!=a["sha256"] or anterior["parametros"]!=params:
                raise ValueError("Resultado CUDA cacheado incompativel")
            print("CACHE",job,flush=True);continue
        entrada=destino/a["arquivo"]
        if sha256(entrada.read_bytes()).hexdigest()!=a["sha256"]:raise ValueError("Asset alterado")
        dados=np.load(entrada,allow_pickle=False)
        with reservar_gpu(destino,job):
            inicio=perf_counter()
            x=cp.asarray(np.asfortranarray(dados["x_train"],dtype=np.float64))
            y=cp.asarray(dados["y_train"],dtype=cp.int32)
            v=cp.asarray(np.asfortranarray(dados["x_val"],dtype=np.float64))
            cp.cuda.runtime.deviceSynchronize()
            transferencia=perf_counter()-inicio
            modelo=SVC(**params,output_type="cupy")
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always")
                inicio=perf_counter();modelo.fit(x,y)
                cp.cuda.runtime.deviceSynchronize();ajuste=perf_counter()-inicio
            inicio=perf_counter()
            pred=cp.asnumpy(modelo.predict(v)).astype(int)
            # As classes alfabeticas sao 0=anomaly, 1=normal: a margem positiva e normal.
            score=-cp.asnumpy(modelo.decision_function(v)).reshape(-1)
            cp.cuda.runtime.deviceSynchronize();previsao=perf_counter()-inicio
            estado=getattr(modelo,"fit_status_",None)
            estado=int(cp.asnumpy(estado).reshape(-1)[0]) if estado is not None else None
            it=getattr(modelo,"n_iter_",None)
            it=cp.asnumpy(it).tolist() if it is not None else None
            nome_gpu=cp.cuda.runtime.getDeviceProperties(0)["name"]
            if isinstance(nome_gpu,bytes):nome_gpu=nome_gpu.decode()
            if not np.isfinite(score).all() or not set(pred).issubset({0,1}):raise ValueError("Saida CUDA invalida")
            r={"job":job,"modelo":"svm_rbf_cuda","preparo":a["preparo"],"fold":a["fold"],
               "asset_sha256":a["sha256"],"parametros":params,"backend":"cuml_cuda_direto",
               "parametros_backend":{"output_type":"cupy","dtype":"float64"},
               "versoes":{"cuml":cuml.__version__,"cupy":cp.__version__,"numpy":np.__version__},
               "python":platform.python_version(),"plataforma":platform.platform(),
               "pred_codigos":pred.tolist(),"escores_anomalia":score.astype(float).tolist(),
               "segundos_ajuste":ajuste,"segundos_previsao":previsao,
               "segundos_transferencia":transferencia,"elegivel":estado==0,"iteracoes":it,
               "fit_status":estado,"epocas":None,"perdas":[],"avisos":[str(w.message) for w in avisos],
               "gpu":nome_gpu,"cuda_runtime":cp.cuda.runtime.runtimeGetVersion(),
               "cuda_driver":cp.cuda.runtime.driverGetVersion(),"memoria_gpu_pico":None}
            del modelo,x,y,v
            gc.collect();cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.runtime.deviceSynchronize()
        tmp=arquivo.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding="utf-8");tmp.replace(arquivo)
        print("AJUSTE_CUDA",job,f"{ajuste:.1f}s",f"status={estado}",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destino",default="temp/comparacao_completa")
    p.add_argument("--folds",type=int,nargs="+",default=[1,2,3,4,5])
    a=p.parse_args();executar(a.destino,a.folds)
