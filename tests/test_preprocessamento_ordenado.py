"""Verifica ordem, isolamento e preservacao da validacao com dados sinteticos."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from comparar_preprocessamento_ordenado import plano_experimentos, preparar_populacao, salvar_resumos
from dados_etapa2 import escolher_linhas, preparar_base
from preprocessamento_ordenado import ConfiguracaoOrdenada, ORDEM, PipelineOrdenado
from scripts.preparar_notebooks_etapa3 import comparacoes_equivalentes
from stage3_evaluation import Configuracao, calcular_metricas
from tecnicas_etapa2 import transformar
from tests.test_stage3_evaluation import fixture


class OrdemTest(unittest.TestCase):
    def setUp(self):
        self.dados=fixture()
        self.x=preparar_base(self.dados)[0]["C"]
        self.y=self.dados["class"].to_numpy()
        self.base=ConfiguracaoOrdenada("teste",balanceamento="nenhum")

    def test_referencia_equivale_preparo_anterior(self):
        indices=escolher_linhas(self.x,self.y,np.arange(80),"sem_duplicatas")
        antigo_tr,antigo_val,antigo_y=transformar(self.x,self.y,np.arange(80),np.arange(80,100),
                                                Configuracao("antiga","random_forest"))
        pipe=PipelineOrdenado(self.base)
        novo_tr,novo_y=pipe.fit_resample(self.x.iloc[indices],self.y[indices])
        novo_val=pipe.transform(self.x.iloc[80:])
        # Organizacao em memoria pode mudar a soma de floats no scaler em ~1e-16.
        np.testing.assert_allclose(antigo_tr,novo_tr,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(antigo_val,novo_val,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(antigo_y,novo_y)

    def test_ordem_exata_e_validacao_intacta_em_todos_candidatos(self):
        treino=self.x.iloc[:80].copy()
        val=self.x.iloc[80:].copy()
        val.loc[val.index[-1],"duration"]=1e12
        val.loc[val.index[0],"service"]="categoria_nova"
        original=val.copy(deep=True)
        for cfg in plano_experimentos():
            with self.subTest(cfg=cfg.nome):
                pipe=PipelineOrdenado(cfg)
                a,b=pipe.fit_resample(treino,self.y[:80])
                v=pipe.transform(val)
                self.assertEqual(tuple(r["etapa"] for r in pipe.auditoria_),ORDEM)
                self.assertEqual(v.shape,(20,a.shape[1]))
                self.assertEqual(len(a),len(b))
                self.assertTrue(np.isfinite(v).all())
                self.assertFalse(set(pipe.indices_origem_)&set(val.index))
                assert_frame_equal(val,original)

    def test_mudar_validacao_nao_altera_ajuste(self):
        val_a=self.x.iloc[80:].copy()
        val_b=val_a.copy()
        val_b.loc[:,"duration"]=1e15
        val_b.loc[:,"service"]="servico_exclusivo_validacao"
        for extra in ({"outliers":"zscore3"},{"outliers":"iqr1_5"},
                      {"discretizacao":"quantis5"},{"reducao":"pca60"},
                      {"instancias":"enn3"}):
            with self.subTest(extra=extra):
                pipe=PipelineOrdenado(replace(self.base,**extra))
                a,b=pipe.fit_resample(self.x.iloc[:80],self.y[:80])
                eventos=list(pipe.auditoria_)
                pipe.transform(val_a)
                pipe.transform(val_b)
                self.assertEqual(pipe.auditoria_,eventos)
                outro=PipelineOrdenado(replace(self.base,**extra))
                aa,bb=outro.fit_resample(self.x.iloc[:80],self.y[:80])
                np.testing.assert_array_equal(a,aa)
                np.testing.assert_array_equal(b,bb)

    def test_outlier_apenas_treino_antes_imputacao(self):
        x=self.x.copy()
        x.loc[0,"duration"]=1e12
        x.loc[2,"duration"]=np.nan
        pipe=PipelineOrdenado(replace(self.base,outliers="zscore3"))
        a,b=pipe.fit_resample(x.iloc[:80],self.y[:80])
        self.assertNotIn(0,pipe.indices_origem_)
        self.assertIn(2,pipe.indices_origem_)
        self.assertLess(len(b),80)
        self.assertEqual(pipe.transform(x.iloc[[0,2,90]]).shape[0],3)
        self.assertEqual(pipe.auditoria_[1]["linhas_antes"],len(b))

    def test_escala_fit_somente_treino_e_categorias_novas(self):
        x=self.x.copy()
        x.loc[0,"duration"]=np.nan
        pipe=PipelineOrdenado(self.base)
        pipe.fit_resample(x.iloc[:80],self.y[:80])
        dur=pipe.numericas_.index("duration")
        esperado=x.iloc[:80]["duration"].fillna(x.iloc[:80]["duration"].median()).mean()
        self.assertAlmostEqual(pipe.normalizador_.mean_[dur],esperado)
        medias=pipe.normalizador_.mean_.copy()
        val=x.iloc[80:].copy()
        val.loc[:,"duration"]=1e12
        val.loc[:,"service"]="novo"
        pipe.transform(val)
        np.testing.assert_array_equal(medias,pipe.normalizador_.mean_)
        self.assertNotIn("novo",pipe.codificador_.categories_[1])

    def test_enn_preserva_classe_minoria_e_balanceamento_vem_depois(self):
        cfg=replace(self.base,instancias="enn3",balanceamento="over_0_5")
        pipe=PipelineOrdenado(cfg)
        pipe.fit_resample(self.x,self.y)
        enn=pipe.auditoria_[6]
        self.assertEqual(enn["classes_depois"]["anomaly"],20)
        self.assertEqual(pipe.auditoria_[7]["linhas_antes"],enn["linhas_depois"])
        self.assertEqual(pipe.transform(self.x).shape[0],100)

    def test_deduplicacao_antes_dos_folds_preserva_conflitos(self):
        dados=self.dados.copy()
        dados.loc[1,"class"]="anomaly" # entradas iguais, classe oposta a normal? grupo0 ja anomaly
        dados.loc[3,"class"]="anomaly" # grupo1 era normal: conflito genuino preservado
        original=dados.copy(deep=True)
        slide,indices=preparar_populacao(dados,"slide")
        hist,_=preparar_populacao(dados,"historico")
        self.assertEqual(len(hist),100)
        self.assertEqual(len(slide),51)
        self.assertIn(2,indices)
        self.assertIn(3,indices)
        assert_frame_equal(dados,original)

    def test_validacao_com_colunas_diferentes_e_rejeitada(self):
        pipe=PipelineOrdenado(self.base)
        pipe.fit_resample(self.x,self.y)
        with self.assertRaises(ValueError): pipe.transform(self.x.iloc[:1,::-1])


class PortabilidadeTest(unittest.TestCase):
    def notebook(self, fonte, nome="a.py"):
        return json.dumps({"cells":[{"cell_type":"code","id":"fonte-a", "metadata":{},
                          "source":[f"(CODIGO/{nome!r}).write_bytes({fonte!r})"],
                          "outputs":[],"execution_count":None}]})

    def test_quebras_de_linha_equivalentes(self):
        self.assertTrue(comparacoes_equivalentes(self.notebook(b"x=1\n"),self.notebook(b"x=1\r\n")))

    def test_codigo_diferente_continua_divergente(self):
        self.assertFalse(comparacoes_equivalentes(self.notebook(b"x=1\n"),self.notebook(b"x=2\r\n")))

    def test_destino_diferente_continua_divergente(self):
        self.assertFalse(comparacoes_equivalentes(self.notebook(b"x=1\n"),self.notebook(b"x=1\n","b.py")))


class ResumoTest(unittest.TestCase):
    def registros(self):
        registros=[]
        for fold in range(1,6):
            y=["normal","anomaly"]
            registros.append({"configuracao":{"nome":"rf_referencia"},"protocolo":"slide",
                              "fold":fold,"elegivel":True,"metricas":calcular_metricas(y,y),
                              "indices_validacao":[2*(fold-1),2*(fold-1)+1],
                              "rotulos_reais":y,"previsoes":y,"auditoria":[],"avisos":[],
                              "linhas_ajuste":8,"colunas":3,"epocas":None,
                              "segundos_preparo":.1,"segundos_modelo":.2})
        return registros

    def test_resumo_recalcula_totais_e_nao_publica_indices_ou_rotulos(self):
        m={"protocolo":"slide","registros":10,"linhas_oficiais":list(range(10)),"divisoes":[]}
        with tempfile.TemporaryDirectory() as pasta:
            _,tabela=salvar_resumos([m],self.registros(),pasta)
            self.assertEqual(tabela.iloc[0].f1_macro_media,1.)
            self.assertEqual(tabela.iloc[0].tp_total,5)
            self.assertEqual(tabela.iloc[0].tn_total,5)
            publico=(Path(pasta)/"resultados.json").read_text(encoding="utf-8")
            for chave in ("indices_validacao","rotulos_reais","previsoes","linhas_oficiais"):
                self.assertNotIn('"'+chave+'"',publico)

    def test_resultado_incompleto_e_rejeitado(self):
        m={"protocolo":"slide","registros":10}
        with tempfile.TemporaryDirectory() as pasta:
            with self.assertRaises(ValueError): salvar_resumos([m],self.registros()[:-1],pasta)

    def test_validacao_repetida_e_rejeitada(self):
        m={"protocolo":"slide","registros":10}
        r=self.registros()
        r[-1]["indices_validacao"]=r[0]["indices_validacao"]
        with tempfile.TemporaryDirectory() as pasta:
            with self.assertRaises(AssertionError): salvar_resumos([m],r,pasta)


if __name__=="__main__":
    unittest.main()
