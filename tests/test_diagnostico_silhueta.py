"""Confere o significado da silhueta quando os rotulos sao as origens."""

import unittest
import numpy as np
from diagnostico_divisoes_silhueta import amostrar,silhueta_origens


class SilhuetaOrigensTest(unittest.TestCase):
    def test_origens_separadas_tem_silhueta_alta(self):
        rng=np.random.default_rng(7)
        a=rng.normal(-5,.1,(80,2))
        b=rng.normal(5,.1,(80,2))
        r=silhueta_origens(a,b,embaralhamentos=5)
        self.assertGreater(r['silhueta_origem'],.9)
        self.assertLess(abs(r['origens_embaralhadas_media']),.05)

    def test_origens_misturadas_nao_sao_clusters_separados(self):
        rng=np.random.default_rng(7)
        x=np.r_[rng.normal(-5,.1,(80,2)),rng.normal(5,.1,(80,2))]
        r=silhueta_origens(x[::2],x[1::2],embaralhamentos=5)
        self.assertLess(abs(r['silhueta_origem']),.05)

    def test_amostra_preserva_proporcao_de_classes_e_e_repetivel(self):
        y=np.array(['normal']*80+['anomaly']*20)
        a=amostrar(y,50,42)
        b=amostrar(y,50,42)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(len(set(a)),50)
        self.assertEqual(np.sum(y[a]=='anomaly'),10)

    def test_metrica_nao_altera_matrizes(self):
        rng=np.random.default_rng(8)
        a,b=rng.normal(size=(2,30,4))
        aa,bb=a.copy(),b.copy()
        silhueta_origens(a,b,embaralhamentos=3)
        np.testing.assert_array_equal(a,aa)
        np.testing.assert_array_equal(b,bb)


if __name__=='__main__':
    unittest.main()
