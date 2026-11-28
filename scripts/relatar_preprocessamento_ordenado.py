"""Tabelas, figuras e interpretacao dos resultados agregados, sem treinar."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def gerar(pasta):
    pasta=Path(pasta)
    df=pd.read_csv(pasta/"comparacao.csv")
    dados=json.loads((pasta/"resultados.json").read_text(encoding="utf-8"))
    principal=df[df.protocolo=="slide"].set_index("configuracao")
    rf=principal[principal.index.str.startswith("rf_")].sort_values("f1_macro_media")
    mlp=principal[principal.index.str.startswith("mlp_")].sort_values("f1_macro_media")
    for tabela,nome,titulo in [(rf,"comparacao_rf.png","Random Forest: etapas na ordem do slide"),
                               (mlp,"comparacao_escalas_mlp.png","Rede pequena: normalizacao, 120 epocas")]:
        fig,ax=plt.subplots(figsize=(10,max(3,.36*len(tabela)+1)))
        ax.barh(tabela.index,tabela.f1_macro_media,xerr=tabela.f1_macro_desvio,capsize=3)
        ax.set(xlim=(0,1),xlabel="F1-macro: media e desvio amostral de cinco folds",title=titulo)
        fig.tight_layout()
        fig.savefig(pasta/nome,dpi=150,bbox_inches="tight")
        plt.close(fig)

    texto=["# Comparacao do pre-processamento na ordem da professora", "",
           "Estudo exploratorio complementar a Etapa 3; os resultados historicos foram preservados.", "",
           "## Protocolo e populacoes", "",
           "Nao foi utilizado o teste oficial sem rotulos. Todos os candidatos de cada protocolo usam "
           "os mesmos cinco folds de StratifiedGroupKFold, semente 42. Grupos com entradas C iguais "
           "permanecem juntos. Os parametros dos candidatos foram definidos antes dos resultados; "
           "nao ha busca adaptativa ou selecao interna neste estudo de tecnicas fixas.", "",
           "Na execucao local, folds independentes foram calculados em processos separados, "
           "com uma thread numerica por processo e checkpoints isolados. Os tempos sao "
           "informativos e variam com a carga da maquina; nao foram usados para selecionar tecnicas.", ""]
    for m in dados["manifestos"]:
        texto.append(f"- **{m['protocolo']}**: {m['registros']:,} registros; classes {m['classes']}. "+
                     ("Mantem a populacao anterior, remove duplicatas somente do ajuste de cada fold."
                      if m['protocolo']=="historico" else
                      "Remove duplicatas de entradas C corrigidas + classe antes dos folds, como no slide. "
                      "Preserva duas linhas de mesmo grupo quando os rotulos sao opostos."))
    texto += ["", "As populacoes e os folds desses dois protocolos diferem. Suas medias nao devem ser "
              "subtraidas como se fossem resultados pareados. Cada variante abaixo e comparada com "
              "a referencia da mesma familia, na mesma populacao e nos mesmos folds.", "",
              "## Ordem e escolhas fixadas", "",
              "Limpeza deterministica e deduplicacao -> folds -> outliers -> imputacao -> discretizacao "
              "-> codificacao -> normalizacao -> reducao de atributos -> selecao de instancias "
              "-> balanceamento -> classificador. Etapas desativadas sao registradas explicitamente.", "",
              "- Outliers: nenhum, Z-score com limite 3, ou IQR com multiplicador 1,5, antes da imputacao. "
              "Limites calculados somente no treino. As sete medidas avaliadas sao duration, src_bytes, "
              "dst_bytes, count, srv_count, dst_host_count e dst_host_srv_count. Flags e taxas nao foram "
              "incluidos nesse filtro. IQR zero segue a formula, sem mudar o limiar depois dos resultados.",
              "- Imputacao: mediana para numericos e categoria explicita para ausencias nominais. "
              "As estrategias de imputacao ja comparadas na Etapa 2 nao foram repetidas aqui.",
              "- Discretizacao: cinco intervalos de largura igual ou por quantis nas mesmas sete medidas. "
              "Os intervalos sao codificados como categorias; nao como distancias entre numeros de bins.",
              "- Codificacao: one-hot ou codigos inteiros, com tratamento de categorias desconhecidas.",
              "- Escala: Z-score, Min-Max, RobustScaler ou nenhuma; ajuste exclusivamente no treino, "
              "somente nos numericos que nao foram discretizados.",
              "- Reducao: nenhuma, PCA de ate 60 componentes ou filtro ANOVA de ate 60 atributos. "
              "PCA/filtro aprendem somente no treino, antes de ENN e balanceamento.",
              "- Instancias: nenhuma ou ENN com tres vizinhos, removendo somente da classe majoritaria. "
              "CNN nao faz parte deste plano; ENN e a tecnica de selecao de instancias testada.",
              "- Balanceamento: nenhum, oversampling ou undersampling aleatorios, razao anomaly/normal "
              "de 0,5. So o treino recebe fit_resample. Outliers/ENN nao removem linhas da validacao.",
              "- RF: 100 arvores, profundidade livre, min_samples_leaf=2, max_features=sqrt, sem pesos. "
              "Rede pequena: 16 neuronios ocultos, ReLU, retropropagacao e Adam, 120 epocas completas.", "",
              "A candidata rf_todas_etapas ativa Z-score para outliers, discretizacao por quantis, "
              "one-hot, padronizacao, PCA, ENN e oversampling, na ordem do slide. Os demais testes "
              "alteram um fator por vez em relacao a referencia de sua familia.", "",
              "## Comparacoes na populacao do slide", "",
              "Precisao e recall abaixo referem-se a anomaly. Desvio entre folds nao e intervalo "
              "de confianca. A diferenca pareada e calculada fold a fold.", "",
              "| Candidata | F1-macro medio | Desvio | Precisao anomaly | Recall anomaly | Delta de F1 | Folds melhores |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for nome,r in principal.iterrows():
        texto.append(f"| {nome} | {r.f1_macro_media:.6f} | {r.f1_macro_desvio:.6f} | "
                     f"{r.precisao_anomaly_media:.4%} | {r.recall_anomaly_media:.4%} | "
                     f"{r.delta_f1_referencia:+.6f} | {int(r.folds_melhores)}/5 |")
    texto += ["", "## Retirada de linhas e risco de apagar intrusoes", "",
              "As contagens abaixo somam os cinco treinos, que se sobrepoem. Nao representam "
              "instancias unicas da base. A classe foi usada somente para auditar a retirada; "
              "os limites de outliers nao usam os rotulos.", "",
              "| Candidata | Etapa | Linhas retiradas nos treinos | Anomalias retiradas nos treinos |",
              "|---|---|---:|---:|"]
    for nome in ("rf_outliers_z3","rf_outliers_iqr","rf_enn3","rf_todas_etapas"):
        etapas=[a for a in dados["auditoria_etapas"] if a["protocolo"]=="slide" and a["configuracao"]==nome]
        for etapa in ("outliers","selecao_instancias"):
            escolhidas=[a for a in etapas if a["etapa"]==etapa and a["metodo"] not in ("nenhum","nenhuma")]
            if not escolhidas: continue
            retiradas=sum(a["linhas_antes"]-a["linhas_depois"] for a in escolhidas)
            anomalias=sum(a.get("classes_antes",a["classes_depois"])["anomaly"]-a["classes_depois"]["anomaly"]
                          for a in escolhidas)
            texto.append(f"| {nome} | {etapa} | {retiradas} | {anomalias} |")
    melhor=rf.sort_values("f1_macro_media",ascending=False).iloc[0]
    melhor_nome=rf.sort_values("f1_macro_media",ascending=False).index[0]
    escala=mlp.sort_values("f1_macro_media",ascending=False).index[0]
    texto += ["", "## Leitura dos resultados e limites", "",
              f"Nesta populacao e nestes folds, a RF com maior media foi **{melhor_nome}**, "
              f"F1-macro **{melhor.f1_macro_media:.6f} +/- {melhor.f1_macro_desvio:.6f}**. "
              f"A maior media entre as quatro escalas da rede foi **{escala}**.", "",
              "A maior media nao prova superioridade estatistica nem autoriza trocar automaticamente "
              "o pipeline final. Os folds ja foram consultados historicamente; a escolha baseada neste "
              "estudo deve ser descrita como exploratoria. A avaliacao final independente permanece "
              "com o gabarito do teste oficial, que nao foi utilizado.", "",
              "A ordem do slide define dependencias e isolamento. Nao exige apagar todo valor extremo "
              "ou manter todas as tecnicas ativas. A candidata com todas as etapas testa o efeito "
              "conjunto; a decisao deve considerar F1, recall, falsos positivos/negativos e perda de "
              "anomalias, preservando as comparacoes que pioram o resultado.", "",
              "As tabelas por divisao incluem TP, TN, FP, FN e duracoes. resultados.json guarda o "
              "hash da base, fontes, configuracoes, avisos e auditoria de cada etapa. Predicoes, rotulos "
              "e indices por linha ficam somente nos checkpoints ignorados em temp/.", ""]
    (pasta/"diagnostico.md").write_text("\n".join(texto),encoding="utf-8")
    return pasta/"diagnostico.md"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pasta",nargs="?",default="output/preprocessamento_ordenado")
    print(gerar(p.parse_args().pasta))
