"""Audita a execução completa a partir dos CSVs e previsões privadas por linha."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from comparacao_completa_modelos import MODELOS, configuracao_modelo, id_job, metricas_completas
from comparar_preprocessamento_ordenado import preparar_populacao
from dados_etapa2 import carregar_treino, preparar_base, SEMENTE


def verificar(dados, destino, conferir_referencia=False):
    destino = Path(destino)
    mf = json.loads((destino/"manifesto.json").read_text(encoding="utf-8"))
    if sha256(Path(dados).read_bytes()).hexdigest() != mf["sha256_dados"]:
        raise AssertionError("CSV diferente do utilizado na preparação")
    base, _ = preparar_populacao(carregar_treino(dados), "slide")
    reps, grupos = preparar_base(base)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE).split(
        reps["C"], base["class"], grupos))
    jobs, epocas, status_cuda, met = [], [], [], {}
    for a in mf["assets"]:
        entrada = destino/a["arquivo"]
        assert sha256(entrada.read_bytes()).hexdigest() == a["sha256"]
        tr, va = folds[a["fold"]-1]
        assert not set(grupos.iloc[tr]) & set(grupos.iloc[va])
        with np.load(entrada, allow_pickle=False) as d:
            np.testing.assert_array_equal(d["indices_val"], va)
            np.testing.assert_array_equal(d["y_val"], (base["class"].iloc[va] == "normal").astype(int))
            assert d["x_val"].shape[0] == len(va)
            assert d["x_train"].dtype == np.float64 and np.isfinite(d["x_train"]).all()
            assert d["x_val"].dtype == np.float64 and np.isfinite(d["x_val"]).all()
            assert a["validacao"]["fit"] is False and a["validacao"]["balanceada"] is False
            assert a["validacao"]["parametros_inalterados"] is True
            for modelo in MODELOS:
                if modelo == "rf_pesos" and a["preparo"] != "sem":
                    continue
                job = id_job(modelo, a)
                r = json.loads((destino/"resultados"/(job+".json")).read_text(encoding="utf-8"))
                assert r["job"] == job and r["modelo"] == modelo and r["fold"] == a["fold"]
                assert r["preparo"] == a["preparo"] and r["asset_sha256"] == a["sha256"]
                assert r["parametros"] == configuracao_modelo(modelo, a["gamma"])
                assert r["elegivel"] is True, job
                if modelo.startswith("svm_rbf"):
                    assert r["fit_status"] == 0, job
                if modelo == "svm_linear":
                    assert r["iteracoes"] < 100000, job
                if modelo.startswith("mlp_") or modelo == "pytorch_cuda":
                    assert r["epocas"] == len(r["perdas"]) == 120, job
                    assert np.isfinite(r["perdas"]).all()
                    epocas.append(r["epocas"])
                if modelo == "svm_rbf_cuda":
                    assert r["backend"] == "cuml_cuda_direto" and r["gpu"]
                    assert r["parametros_backend"]["dtype"] == "float64"
                    status_cuda.append(r["fit_status"])
                if modelo == "pytorch_cuda":
                    assert r["backend"] == "pytorch_cuda" and r["gpu"]
                pred, score = np.asarray(r["pred_codigos"]), np.asarray(r["escores_anomalia"])
                assert pred.shape == score.shape == d["y_val"].shape
                assert np.isfinite(score).all() and set(pred).issubset({0, 1})
                m = metricas_completas(d["y_val"], pred, score)
                tn = int(((d["y_val"] == 1) & (pred == 1)).sum())
                tp = int(((d["y_val"] == 0) & (pred == 0)).sum())
                fn = int(((d["y_val"] == 0) & (pred == 1)).sum())
                fp = int(((d["y_val"] == 1) & (pred == 0)).sum())
                assert (m["tn"], m["tp"], m["fn"], m["fp"]) == (tn, tp, fn, fp)
                f1 = ((2*tp/(2*tp+fp+fn))+(2*tn/(2*tn+fp+fn)))/2
                assert abs(f1-m["f1_macro"]) < 1e-12
                met.setdefault((modelo, a["preparo"]), []).append(f1)
                jobs.append(job)
        if a["preparo"] == "sem":
            with np.load(destino/f"fold{a['fold']}_sem.npz", allow_pickle=False) as sem, \
                 np.load(destino/f"fold{a['fold']}_over.npz", allow_pickle=False) as over:
                for campo in ("x_val", "y_val", "indices_val"):
                    np.testing.assert_array_equal(sem[campo], over[campo])
    assert len(set(jobs)) == 75 and len(epocas) == 30 and len(status_cuda) == 10
    assert len(met) == 15 and all(len(v) == 5 for v in met.values())
    # A referência anterior foi ajustada pelo mesmo protocolo e deve ser reproduzida.
    if conferir_referencia:
        assert abs(np.mean(met[("rf", "over")])-.8635926024111727) < 1e-10
    prova = dict(ajustes=75, configuracoes=15, folds=5, registros=len(base),
                 redes_ajustes=30, epocas_por_rede=120, svm_cuda_ajustes=10,
                 svm_cuda_status=status_cuda, matrizes_validacao_identicas=True,
                 grupos_sem_cruzamento=True, matrizes_f1_recalculadas=True,
                 referencia_rf_reproduzida=True if conferir_referencia else None)
    print(json.dumps(prova, ensure_ascii=False, indent=2))
    return prova


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados", required=True)
    p.add_argument("--destino", default="temp/comparacao_completa")
    p.add_argument("--conferir-referencia", action="store_true")
    a = p.parse_args()
    verificar(a.dados, a.destino, a.conferir_referencia)
