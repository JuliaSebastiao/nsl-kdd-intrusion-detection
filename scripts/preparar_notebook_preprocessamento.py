"""Gera notebook independente para o estudo da ordem do pre-processamento."""

import json
from pathlib import Path


from scripts._projeto import RAIZ, fonte as localizar_fonte, notebook as localizar_notebook, REQUISITOS_CPU


def gerar():
    celulas=[]
    def cell(tipo,identificador,texto):
        c={"cell_type":tipo,"id":identificador,"metadata":{},"source":texto.strip().splitlines(keepends=True)}
        if tipo=="code": c.update(outputs=[],execution_count=None)
        celulas.append(c)

    cell("markdown","introducao","""
# Comparação do pré-processamento na ordem da professora

**Inteligência Artificial · PUC Minas · Grupo 3**

Davi Lucas Dias Morais; Gabriel Marques Fantini; Julia Nathalia Sebastião Pinto;
Thiago Tavares Willcox Noronha; Túlio Geraldo da Costa Silva.

Este estudo complementar usa **somente treino.csv** e preserva os experimentos anteriores.
Execute todas as células em CPU e forneça o CSV oficial quando solicitado.
O notebook contém todas as funções e prepara as dependências; dispensa clonar o repositório.

O controle histórico preserva as 69.833 linhas. O protocolo do slide remove duplicatas
de entradas C corrigidas + classe antes de criar os folds. As duas populações têm métricas
distintas: compare candidatas somente dentro de cada protocolo.

São 105 ajustes, incluindo redes com **120 épocas completas**, em cinco divisões por grupos.
Os parâmetros são fixos antes dos resultados. A comparação é exploratória e não fornece
um novo teste independente. O teste oficial sem rótulos não é utilizado.

Os checkpoints contêm previsões e índices por linha e ficam em `temp/`, fora do Git.
Para preservar o progresso entre sessões, monte seu Drive e defina `NSLKDD_DESTINO`
para uma pasta persistente. A duração depende da máquina e pode chegar a dezenas de minutos.
""")
    cell("markdown","metodo","""
## Sequência controlada

Limpeza por regras fixas e deduplicação → divisões por grupos → **outliers → imputação →
discretização → codificação → normalização → redução de atributos → seleção de instâncias →
balanceamento → modelo**.

Cada etapa aprende somente no treino do fold. A validação recebe apenas transformações
com os parâmetros aprendidos, preservando todas as linhas, inclusive valores extremos.
Outliers, ENN e balanceamento atuam somente no treino. O registro de auditoria confere
a ordem antes de permitir a chamada ao classificador. Etapas desativadas ficam explícitas.

Outliers: Z-score com limite 3 ou IQR com fator 1,5. Discretização: cinco intervalos uniformes
ou por quantis. Essas duas operações investigam duração, bytes e quatro contagens de conexões.
Imputação: mediana e categoria de ausência. Codificação: one-hot ou inteiros. Escala:
Z-score, Min-Max, robusta ou nenhuma. Redução: PCA/ANOVA de até 60 atributos. Instâncias:
ENN com três vizinhos na classe majoritária. Balanceamento: aleatório, razão 0,5.

A RF mantém 100 árvores e os parâmetros da referência anterior. A rede pequena mantém
16 neurônios, ReLU, retropropagação e Adam por 120 épocas. A candidata `rf_todas_etapas`
ativa conjuntamente as oito etapas, na mesma ordem. As demais alteram um fator por vez.
Nem toda técnica precisa permanecer ativa no pipeline final: a decisão depende dos resultados.
""")
    cell("code","ambiente",'''
import json, os, subprocess, sys
from pathlib import Path
from IPython.display import display, Markdown, Image, HTML

if sys.version_info < (3,12):
    raise RuntimeError("Use um runtime Python 3.12 ou posterior compativel com as versoes fixadas.")
BASE=Path("temp/notebook_preprocessamento_ordenado").resolve()
CODIGO=BASE/"codigo"
CODIGO.mkdir(parents=True,exist_ok=True)
DESTINO=Path(os.environ.get("NSLKDD_DESTINO","temp/estudo_ordem")).resolve()
SAIDA=DESTINO/"resumo"
AMBIENTE=os.environ.copy()
AMBIENTE.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONIOENCODING="utf-8")
''')
    pins=[s.strip() for s in REQUISITOS_CPU.read_text(encoding="utf-8").splitlines()
          if s.strip() and not s.startswith("#")]+["matplotlib==3.10.8"]
    verificador="""import json, sys
from importlib.metadata import version, PackageNotFoundError
def obter(nome):
    try:
        return version(nome)
    except PackageNotFoundError:
        return None
print(json.dumps({nome: obter(nome) for nome in sys.argv[1:]}))
"""
    cell("code","dependencias",f'''
PINS={pins!r}
consulta={verificador!r}
atuais=json.loads(subprocess.check_output([sys.executable,"-c",consulta,*[p.split("==")[0] for p in PINS]],text=True))
if any(atuais.get(p.split("==")[0])!=p.split("==")[1] for p in PINS):
    BIBLIOTECAS=BASE/"bibliotecas"
    subprocess.run([sys.executable,"-m","pip","install","--quiet","--upgrade","--target",str(BIBLIOTECAS),*PINS],check=True)
    AMBIENTE["PYTHONPATH"]=str(BIBLIOTECAS)+os.pathsep+AMBIENTE.get("PYTHONPATH","")
print("Dependências preparadas. Os experimentos rodam em processo separado.")
''')
    for nome in ("dados_etapa2.py","tecnicas_etapa2.py","stage3_evaluation.py",
                 "preprocessamento_ordenado.py","comparar_preprocessamento_ordenado.py",
                 "relatar_preprocessamento_ordenado.py"):
        original=localizar_fonte(nome).read_bytes()
        fonte=original.decode("utf-8").replace("\r\n","\n")
        if "'''" in fonte:
            raise ValueError(f"Delimitador de fonte inesperado em {nome}")
        codigo="codigo = r'''"+fonte+"'''\n"
        if b"\r\n" in original:
            assert fonte.replace("\n","\r\n").encode("utf-8")==original
            codigo+="codigo = codigo.replace('\\n', '\\r\\n')\n"
        codigo+=f"(CODIGO/{nome!r}).write_bytes(codigo.encode('utf-8'))"
        cell("code","fonte-"+nome.replace(".py","").replace("_","-"),
             codigo)
    cell("code","base",'''
candidatos=[Path(os.environ["NSLKDD_TREINO"])] if "NSLKDD_TREINO" in os.environ else []
candidatos += [Path("data/raw/treino.csv"),Path("treino.csv"),Path("/content/treino.csv")]
DATA_PATH=next((p.resolve() for p in candidatos if p.is_file()),None)
if DATA_PATH is None:
    try:
        from google.colab import files
    except ImportError as erro:
        raise FileNotFoundError("Forneça treino.csv ou defina NSLKDD_TREINO.") from erro
    print("Selecione somente o treino.csv oficial do Canvas.")
    enviados=files.upload()
    if len(enviados)!=1:
        raise ValueError("Forneça somente um arquivo de treino.")
    DATA_PATH=BASE/"treino.csv"
    DATA_PATH.write_bytes(next(iter(enviados.values())))
print("Arquivo de treino localizado; o teste oficial não será solicitado.")
''')
    cell("code","experimentos",'''
subprocess.run([sys.executable,"-u",str(CODIGO/"comparar_preprocessamento_ordenado.py"),
                "--dados",str(DATA_PATH),"--destino",str(DESTINO),"--saida",str(SAIDA)],
               env=AMBIENTE,check=True)
subprocess.run([sys.executable,str(CODIGO/"relatar_preprocessamento_ordenado.py"),str(SAIDA)],
               env=AMBIENTE,check=True)
''')
    cell("code","tabelas",'''
import csv, html
for nome in ("comparacao.csv","resultados_por_divisao.csv"):
    with (SAIDA/nome).open(encoding="utf-8",newline="") as arquivo:
        linhas=list(csv.reader(arquivo))
    display(Markdown("### "+nome))
    display(HTML("<div style='overflow:auto;max-height:500px'><table>"+"".join(
        "<tr>"+"".join("<td>"+html.escape(v)+"</td>" for v in linha)+"</tr>" for linha in linhas)+"</table></div>"))
''')
    cell("code","graficos",'''
for nome in ("comparacao_rf.png","comparacao_escalas_mlp.png"):
    display(Image(filename=str(SAIDA/nome)))
display(Markdown((SAIDA/"diagnostico.md").read_text(encoding="utf-8")))
''')
    nb={"cells":celulas,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                                   "language_info":{"name":"python","version":"3.12"},"colab":{"provenance":[]}},
        "nbformat":4,"nbformat_minor":5}
    destino=localizar_notebook('03_preprocessamento_ordenado_colab.ipynb')
    destino.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return destino


if __name__=="__main__":
    print(gerar())
