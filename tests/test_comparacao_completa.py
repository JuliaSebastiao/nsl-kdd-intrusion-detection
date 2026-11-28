"""Contrato comum dos backends e das matrizes de validacao."""
import unittest,tempfile
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
from comparacao_completa_modelos import (MODELOS,PREPAROS,configuracao_modelo,
                                        criar_modelo,escore,metricas_completas,preparar)
from recursos_comparacao_gpu import reservar_gpu
from preprocessamento_ordenado import ConfiguracaoOrdenada,PipelineOrdenado
from dados_etapa2 import preparar_base
from tests.test_stage3_evaluation import fixture

class ComparacaoCompletaTest(unittest.TestCase):
    def test_plano_tem_75_ajustes(self):
        total=sum(5 for _ in PREPAROS for m in MODELOS if m!='rf_pesos' or _=='sem')
        self.assertEqual(total,75)

    def test_svm_cpu_cuda_mesma_formulacao_e_parametros(self):
        self.assertEqual(configuracao_modelo('svm_rbf_cpu',.01),configuracao_modelo('svm_rbf_cuda',.01))
        self.assertEqual(configuracao_modelo('svm_rbf_cuda',.01)['max_iter'],-1)

    def test_escore_positivo_significa_anomalia(self):
        x=np.array([[0.,0.],[.1,0.],[1.,1.],[.9,1.]])
        y=np.array(['normal','normal','anomaly','anomaly'])
        for nome in ('rf','svm_linear','svm_rbf_cpu'):
            with self.subTest(modelo=nome):
                m=criar_modelo(nome,1.)
                m.fit(x,y)
                scores=escore(m,nome,x)
                self.assertGreater(scores[2:].mean(),scores[:2].mean())

    def test_metricas_codificacao_e_matriz(self):
        y=np.array([1,1,0,0]);pred=np.array([1,0,0,1]);score=np.array([.1,.8,.9,.3])
        m=metricas_completas(y,pred,score)
        for c in ('tn','fp','fn','tp'):self.assertEqual(m[c],1)
        self.assertEqual(m['f1_macro'],.5)
        self.assertEqual(m['roc_auc'],.75)

    def test_lock_gpu_libera_inclusive_em_excecao(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                with reservar_gpu(d,'teste'):
                    self.assertTrue((Path(d)/'gpu.lock').exists())
                    raise RuntimeError('simulacao')
            self.assertFalse((Path(d)/'gpu.lock').exists())

    def test_validacao_segue_ordem_sem_fit_ou_resample(self):
        dados=fixture();x=preparar_base(dados)[0]['C'];y=dados['class'].to_numpy()
        cfg=ConfiguracaoOrdenada('teste',outliers='zscore3',discretizacao='quantis5',
                                 reducao='pca60',instancias='enn3',balanceamento='over_0_5')
        p=PipelineOrdenado(cfg);p.fit_resample(x.iloc[:80],y[:80])
        val=x.iloc[80:].copy();val.loc[val.index[-1],'duration']=1e12
        eventos=[]
        objetos=[(p.imputador_num_,'imputacao'),(p.imputador_cat_,'imputacao'),
                 (p.discretizador_,'discretizacao'),(p.codificador_,'codificacao'),
                 (p.normalizador_,'normalizacao'),(p.redutor_,'reducao_atributos')]
        with ExitStack() as pilha:
            for obj,etapa in objetos:
                original=obj.transform
                def executar(a,*args,fn=original,nome=etapa,**kw):
                    eventos.append(nome);return fn(a,*args,**kw)
                pilha.enter_context(patch.object(obj,'transform',side_effect=executar))
                pilha.enter_context(patch.object(obj,'fit',side_effect=AssertionError('fit na validacao')))
            pilha.enter_context(patch('preprocessamento_ordenado.EditedNearestNeighbours.fit_resample',
                                      side_effect=AssertionError('ENN na validacao')))
            pilha.enter_context(patch('preprocessamento_ordenado.RandomOverSampler.fit_resample',
                                      side_effect=AssertionError('amostragem na validacao')))
            v=p.transform(val)
        self.assertEqual(eventos,['imputacao','imputacao','discretizacao','codificacao','normalizacao','reducao_atributos'])
        self.assertEqual(len(v),len(val))

    def test_assets_mesma_validacao_em_ambos_balanceamentos(self):
        with tempfile.TemporaryDirectory() as d:
            raiz=Path(d);arquivo=raiz/'treino.csv';fixture().to_csv(arquivo,index=False)
            mf=preparar(arquivo,raiz/'assets')
            self.assertEqual(len(mf['assets']),10)
            for fold in range(1,6):
                with np.load(raiz/'assets'/f'fold{fold}_sem.npz',allow_pickle=False) as a, \
                     np.load(raiz/'assets'/f'fold{fold}_over.npz',allow_pickle=False) as b:
                    for campo in ('x_val','y_val','indices_val'):
                        np.testing.assert_array_equal(a[campo],b[campo])
                    self.assertGreater(len(b['y_train']),len(a['y_train']))

if __name__=='__main__':unittest.main()
