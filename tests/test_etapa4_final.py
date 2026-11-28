"""Formato da competição e isolamento da inferência final."""
import unittest
import numpy as np
import pandas as pd
from etapa4_final import entradas_teste,validar_submissao,permutar_grupo,grupos_atributos
from preprocessamento_ordenado import PipelineOrdenado,ConfiguracaoOrdenada
from tests.test_stage3_evaluation import fixture


class Etapa4Test(unittest.TestCase):
    def test_ids_com_zeros_preservados_e_ordem_obrigatoria(self):
        ids=pd.Series(['001','002'],dtype='string')
        s=pd.DataFrame({'id':ids,'class_prevista':['normal','anomaly']})
        validar_submissao(s,ids)
        for invalida in (s.iloc[::-1],s.assign(id=['001','001']),
                         s.assign(class_prevista=['normal','']),s.assign(class_prevista=['normal','ataque'])):
            with self.assertRaises(ValueError):validar_submissao(invalida,ids)

    def test_teste_nunca_contem_alvo_e_id_nao_vira_atributo(self):
        treino=fixture();teste=treino.drop(columns='class').iloc[:3].copy()
        teste.insert(0,'id',pd.Series(['001','002','003'],dtype='string'))
        x=entradas_teste(teste,treino.columns)
        self.assertEqual(len(x),3)
        self.assertNotIn('id',x);self.assertNotIn('class',x)
        pd.testing.assert_frame_equal(x,entradas_teste(teste.assign(id=['a','b','c']),treino.columns))
        for invalido in (teste.assign(**{'class':'normal'}),teste.drop(columns='duration')):
            with self.assertRaises(ValueError):entradas_teste(invalido,treino.columns)

    def test_permutacao_mantem_dummies_validas_e_outras_colunas(self):
        x=np.array([[10,1,0],[20,0,1],[30,1,0]])
        alterado=permutar_grupo(x,[1,2],[1,2,0])
        np.testing.assert_array_equal(alterado[:,0],x[:,0])
        np.testing.assert_array_equal(alterado[:,1:].sum(axis=1),np.ones(3))
        np.testing.assert_array_equal(x,np.array([[10,1,0],[20,0,1],[30,1,0]]))

    def test_grupos_cobrem_todas_as_colunas_uma_vez(self):
        treino=fixture();teste=treino.drop(columns='class').assign(id=np.arange(len(treino)))
        x=entradas_teste(teste,treino.columns)
        p=PipelineOrdenado(ConfiguracaoOrdenada('final'));a,_=p.fit_resample(x,treino['class'])
        grupos=grupos_atributos(p)
        self.assertEqual(len(grupos),40)
        self.assertEqual(sorted(c for v in grupos.values() for c in v),list(range(a.shape[1])))


if __name__=='__main__':unittest.main()
