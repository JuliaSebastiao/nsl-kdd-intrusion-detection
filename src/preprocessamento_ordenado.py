"""Experimentos na ordem dos slides: fit no treino; transform sem remover teste.

As tecnicas sao candidatas experimentais, nao uma nova escolha automatica.
Duplicatas e correcoes deterministicas sao tratadas pelo chamador antes dos folds.
"""

from dataclasses import asdict, dataclass
import warnings

from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import EditedNearestNeighbours, RandomUnderSampler
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (KBinsDiscretizer, MinMaxScaler, OneHotEncoder,
                                   OrdinalEncoder, RobustScaler, StandardScaler)

from dados_etapa2 import NOMINAIS, SEMENTE


ORDEM = ("outliers", "imputacao", "discretizacao", "codificacao", "normalizacao",
         "reducao_atributos", "selecao_instancias", "balanceamento")
# Medidas/contagens estabelecidas antes de observar os resultados. Nao inclui
# flags binarios nem fracoes limitadas a [0,1], cujos extremos podem ser validos.
CONTINUAS = ("duration", "src_bytes", "dst_bytes", "count", "srv_count",
             "dst_host_count", "dst_host_srv_count")


@dataclass(frozen=True)
class ConfiguracaoOrdenada:
    nome: str
    modelo: str = "random_forest"
    outliers: str = "nenhum"
    discretizacao: str = "nenhuma"
    codificacao: str = "onehot"
    escala: str = "zscore"
    reducao: str = "nenhuma"
    instancias: str = "nenhuma"
    balanceamento: str = "over_0_5"
    epocas: int = 120


def contagens(y):
    return {c: int(np.sum(np.asarray(y) == c)) for c in ("normal", "anomaly")}


class PipelineOrdenado:
    """Aprende no treino; outliers, ENN e amostragem nao existem em transform()."""

    def __init__(self, config):
        self.config = config

    def _registrar(self, etapa, metodo, antes, depois, y, **detalhes):
        self.auditoria_.append({"etapa": etapa, "metodo": metodo,
                               "linhas_antes": int(antes), "linhas_depois": int(depois),
                               "classes_depois": contagens(y), **detalhes})

    def _validar_config(self):
        opcoes = {"outliers": {"nenhum", "zscore3", "iqr1_5"},
                  "discretizacao": {"nenhuma", "uniforme5", "quantis5"},
                  "codificacao": {"onehot", "inteiros"},
                  "escala": {"zscore", "minmax", "robusta", "nenhuma"},
                  "reducao": {"nenhuma", "pca60", "filtro60"},
                  "instancias": {"nenhuma", "enn3"},
                  "balanceamento": {"nenhum", "over_0_5", "under_0_5"}}
        for nome, valores in opcoes.items():
            if getattr(self.config, nome) not in valores:
                raise ValueError(f"Opcao desconhecida em {nome}: {getattr(self.config, nome)}")

    def _arrays(self, x):
        if list(x.columns) != self.colunas_:
            raise ValueError("Colunas ou ordem diferentes do treino")
        num = x[self.numericas_].to_numpy(dtype=float, na_value=np.nan).copy()
        num[~np.isfinite(num)] = np.nan
        cat = x[self.categoricas_].to_numpy(dtype=object, na_value=np.nan).copy()
        return num, cat

    def _montar(self, num, cat, *, ajustar):
        """Discretizacao -> codificacao -> escala, cada qual em suas colunas."""
        if self.indices_discretos_:
            bins = (self.discretizador_.fit_transform(num[:, self.indices_discretos_]) if ajustar
                    else self.discretizador_.transform(num[:, self.indices_discretos_]))
            # Bins sao categorias: nao interpretar numeros de intervalos como distancias.
            cat = np.column_stack((cat, bins.astype(int).astype(str)))
        if ajustar:
            self._registrar("discretizacao", self.config.discretizacao, len(num), len(num),
                            self.y_etapa_, atributos=[self.numericas_[i] for i in self.indices_discretos_])
        cod = (self.codificador_.fit_transform(cat) if ajustar else self.codificador_.transform(cat))
        if ajustar:
            self._registrar("codificacao", self.config.codificacao, len(num), len(num), self.y_etapa_,
                            atributos_saida=int(cod.shape[1]))
        restantes = num[:, self.indices_continuos_]
        if self.normalizador_ is not None and restantes.shape[1]:
            restantes = (self.normalizador_.fit_transform(restantes) if ajustar
                          else self.normalizador_.transform(restantes))
        if ajustar:
            self._registrar("normalizacao", self.config.escala, len(num), len(num), self.y_etapa_,
                            atributos_numericos=int(restantes.shape[1]))
        return np.column_stack((restantes, cod))

    def fit_resample(self, x, y):
        self._validar_config()
        if len(x) != len(y) or not len(x):
            raise ValueError("Treino vazio ou alvo desalinhado")
        self.colunas_ = list(x.columns)
        self.categoricas_ = [c for c in NOMINAIS if c in x]
        self.numericas_ = [c for c in x if c not in self.categoricas_]
        self.auditoria_ = []
        self.avisos_ = []
        self.indices_origem_ = np.asarray(x.index).copy()
        y = np.asarray(y).copy()
        num, cat = self._arrays(x)

        # 1. Limites calculados antes da imputacao, apenas em observacoes do treino.
        cols = [c for c in CONTINUAS if c in self.numericas_]
        ix = [self.numericas_.index(c) for c in cols]
        z = num[:, ix]
        mask = np.ones(len(num), dtype=bool)
        self.limites_outliers_ = {}
        if self.config.outliers != "nenhum":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if self.config.outliers == "zscore3":
                    media, desvio = np.nanmean(z, axis=0), np.nanstd(z, axis=0)
                    inf, sup = media - 3 * desvio, media + 3 * desvio
                else:
                    q1, q3 = np.nanquantile(z, [.25, .75], axis=0)
                    iqr = q3 - q1
                    inf, sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            # IQR zero continua seguindo a formula do slide: valores diferentes
            # podem ser removidos. Isso e registrado, nao "corrigido" apos o resultado.
            fora = (z < inf) | (z > sup)
            mask = ~np.any(fora, axis=1)
            self.limites_outliers_ = {
                c: {"inferior": float(a) if np.isfinite(a) else None,
                    "superior": float(b) if np.isfinite(b) else None}
                for c, a, b in zip(cols, inf, sup)}
        antes = len(y)
        classes_antes = contagens(y)
        num, cat, y = num[mask], cat[mask], y[mask]
        self.indices_origem_ = self.indices_origem_[mask]
        self._registrar("outliers", self.config.outliers, antes, len(y), y,
                        classes_antes=classes_antes, limites=self.limites_outliers_)
        if not len(y) or min(contagens(y).values()) == 0:
            raise ValueError("Remocao de outliers eliminou uma classe ou todo o treino")

        # 2. Todas as ausencias antes de discretizar, codificar ou normalizar.
        self.imputador_num_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputador_cat_ = SimpleImputer(strategy="constant", fill_value="__ausente__",
                                          keep_empty_features=True)
        num = self.imputador_num_.fit_transform(num)
        cat = self.imputador_cat_.fit_transform(cat)
        self._registrar("imputacao", "mediana+categoria_ausente", len(y), len(y), y)
        self.y_etapa_ = y

        # 3, 4 e 5. Intervalos somente nas medidas declaradas em CONTINUAS.
        self.indices_discretos_ = ix if self.config.discretizacao != "nenhuma" else []
        self.indices_continuos_ = [i for i in range(num.shape[1]) if i not in self.indices_discretos_]
        self.discretizador_ = None
        if self.indices_discretos_:
            self.discretizador_ = KBinsDiscretizer(
                n_bins=5, encode="ordinal", strategy=("uniform" if self.config.discretizacao == "uniforme5"
                                                     else "quantile"), subsample=None,
                quantile_method="averaged_inverted_cdf")
        self.codificador_ = (OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                             if self.config.codificacao == "onehot" else
                             OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        escalas = {"zscore": StandardScaler, "minmax": MinMaxScaler, "robusta": RobustScaler}
        self.normalizador_ = escalas[self.config.escala]() if self.config.escala in escalas else None
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            matriz = self._montar(num, cat, ajustar=True)
            self.avisos_.extend(str(a.message) for a in avisos)

        # 6. Mesmo conjunto de atributos e mesmas bases de projecao na validacao.
        self.redutor_ = None
        antes_colunas = matriz.shape[1]
        if self.config.reducao == "pca60":
            self.redutor_ = PCA(n_components=min(60, *matriz.shape), svd_solver="full")
            matriz = self.redutor_.fit_transform(matriz)
        elif self.config.reducao == "filtro60":
            self.redutor_ = SelectKBest(f_classif, k=min(60, matriz.shape[1]))
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always")
                matriz = self.redutor_.fit_transform(matriz, y)
                self.avisos_.extend(str(a.message) for a in avisos)
        self._registrar("reducao_atributos", self.config.reducao, len(y), len(y), y,
                        atributos_antes=int(antes_colunas), atributos_depois=int(matriz.shape[1]))

        # 7. ENN do material: limpa somente a classe majoritaria, depois da escala.
        antes = len(y)
        if self.config.instancias == "enn3":
            selecionador = EditedNearestNeighbours(n_neighbors=3, kind_sel="all",
                                                   sampling_strategy="majority", n_jobs=1)
            matriz, y = selecionador.fit_resample(matriz, y)
            self.indices_origem_ = self.indices_origem_[selecionador.sample_indices_]
        self._registrar("selecao_instancias", self.config.instancias, antes, len(y), y)
        if min(contagens(y).values()) == 0:
            raise ValueError("Selecao de instancias eliminou uma classe")

        # 8. Amostragem e somente depois modelo.fit(). Nunca aplicada em transform().
        antes = len(y)
        amostradores = {"over_0_5": RandomOverSampler, "under_0_5": RandomUnderSampler}
        if self.config.balanceamento in amostradores:
            amostrador = amostradores[self.config.balanceamento](sampling_strategy=.5, random_state=SEMENTE)
            matriz, y = amostrador.fit_resample(matriz, y)
            self.indices_origem_ = self.indices_origem_[amostrador.sample_indices_]
        self._registrar("balanceamento", self.config.balanceamento, antes, len(y), y)
        if tuple(a["etapa"] for a in self.auditoria_) != ORDEM:
            raise AssertionError("Ordem de pre-processamento divergente do slide")
        if not np.isfinite(matriz).all():
            raise ValueError("Treino transformado contem valores nao finitos")
        self.n_features_out_ = matriz.shape[1]
        self.configuracao_ = asdict(self.config)
        del self.y_etapa_
        return matriz, y

    def transform(self, x):
        """Preserva todas as linhas, ordem e extremos da validacao/teste."""
        num, cat = self._arrays(x)
        num = self.imputador_num_.transform(num)
        cat = self.imputador_cat_.transform(cat)
        matriz = self._montar(num, cat, ajustar=False)
        if self.redutor_ is not None:
            matriz = self.redutor_.transform(matriz)
        if matriz.shape != (len(x), self.n_features_out_) or not np.isfinite(matriz).all():
            raise AssertionError("Validacao alterada em linhas/atributos ou valores nao finitos")
        return matriz
