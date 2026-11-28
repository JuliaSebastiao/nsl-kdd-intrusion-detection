"""Gera notebook independente com fontes legíveis e preservação exata dos bytes."""
import ast
import json
from pathlib import Path

from scripts._projeto import RAIZ, fonte as localizar_fonte, notebook as localizar_notebook, REQUISITOS_CPU
FONTES = ("comparacao_completa_modelos.py", "svm_cuda_comparacao_completa.py",
          "rede_profunda_comparacao.py", "recursos_comparacao_gpu.py", "dados_etapa2.py",
          "preprocessamento_ordenado.py", "comparar_preprocessamento_ordenado.py",
          "stage3_evaluation.py", "tecnicas_etapa2.py", "relatar_comparacao_completa.py",
          "executar_comparacao_completa.py", "verificar_comparacao_completa.py")


def gerar():
    celulas = []
    def cell(tipo, id, texto):
        c = dict(cell_type=tipo, id=id, metadata={}, source=texto.strip()+"\n")
        if tipo == "code":
            c.update(outputs=[], execution_count=None)
            compile(c["source"], id, "exec")
        celulas.append(c)
    cell("markdown", "introducao", """
# Comparação completa — ordem de pré-processamento da professora

**Inteligência Artificial · PUC Minas · Grupo 3**

Davi Lucas Dias Morais; Gabriel Marques Fantini; Julia Nathalia Sebastião Pinto;
Thiago Tavares Willcox Noronha; Túlio Geraldo da Costa Silva.

No Colab, escolha **Ambiente de execução → Alterar tipo → GPU**. Depois use
**Executar tudo** e envie apenas `treino.csv` quando solicitado. Este notebook
incorpora todas as funções: não requer clonar o GitHub nem enviar módulos Python.
A primeira execução instala ambientes isolados e pode demorar. SVM e PyTorch
CUDA exigem uma GPU real; uma falha não é substituída silenciosamente por CPU.

São **75 ajustes em cinco folds por grupos**: RF, SVM linear, SVM RBF CPU,
SVM RBF CUDA, MLP pequena, MLP profunda e rede PyTorch CUDA, com e sem
sobreamostragem, mais RF com pesos sem amostragem. Todas as redes executam
**120 épocas**, com retropropagação e Adam. SVM usa seu critério de convergência,
que não representa épocas de uma rede neural.

O estudo é exploratório e utiliza somente o treino oficial, já consultado no
desenvolvimento. Não corresponde a um teste final independente nem utiliza
`teste_sem_rotulo.csv`. Nenhum modelo final ou arquivo de submissão é escolhido aqui.
""")
    cell("markdown", "metodo", """
## Ordem e isolamento da avaliação

Limpeza por regras fixas, remoção de atributos excluídos e deduplicação antecedem
os folds. Entradas corrigidas iguais pertencem ao mesmo grupo; rótulos conflitantes
são preservados. Cada registro aparece na validação de exatamente um fold.

**Treino:** outliers → imputação → discretização → codificação → normalização →
redução de atributos → seleção de instâncias → balanceamento → classificador.

A referência mantém mediana, categoria de ausência, one-hot e Z-score.
Outliers, discretização, redução e seleção de instâncias estão explicitamente
desativados, conforme a comparação anterior das técnicas. Testamos ausência de
amostragem e oversampling aleatório com razão anomaly/normal de 0,5.

**Validação:** apenas `transform`, nesta ordem: imputação → discretização quando
ativa → codificação → normalização → projeção quando ativa. Usa os parâmetros
aprendidos no treino, mantém todas as linhas e as mesmas colunas. Não recebe
remoção de outliers, ENN ou balanceamento. O mesmo princípio vale para o teste
oficial quando for realizada a etapa final.

Todos os modelos recebem exatamente as mesmas matrizes por fold e versão,
verificadas por SHA256. CPU e CUDA da SVM recebem C, gamma, tolerância, dados
float64 e ausência de teto explícito de iterações iguais. Os solvers podem divergir
numericamente; a concordância é apresentada separadamente.
""")
    cell("code", "ambiente", '''
import json, os, subprocess, sys
from pathlib import Path
from IPython.display import display, Markdown, Image
BASE=Path("temp/notebook_comparacao_completa").resolve()
CODIGO=BASE/"codigo"
CODIGO.mkdir(parents=True,exist_ok=True)
DESTINO=Path(os.environ.get("NSLKDD_DESTINO","temp/comparacao_completa")).resolve()
SAIDA=DESTINO/"resumo"
AMBIENTE=os.environ.copy()
AMBIENTE.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONIOENCODING="utf-8")
''')
    for nome in FONTES:
        original = localizar_fonte(nome).read_bytes()
        fonte = original.decode("utf-8").replace("\r\n", "\n")
        if "'''" in fonte:
            raise ValueError("Delimitador inesperado: "+nome)
        texto = "codigo = r'''"+fonte+"'''\n"
        if b"\r\n" in original:
            assert fonte.replace("\n", "\r\n").encode("utf-8") == original
            texto += "codigo = codigo.replace('\\n', '\\r\\n')\n"
        texto += f"(CODIGO/{nome!r}).write_bytes(codigo.encode('utf-8'))\n"
        tree = ast.parse(texto)
        # Verifica a fonte extraída do literal, inclusive finais de linha.
        extraida = ast.literal_eval(tree.body[0].value)
        if b"\r\n" in original:
            extraida = extraida.replace("\n", "\r\n")
        assert extraida.encode("utf-8") == original
        cell("code", "fonte-"+nome.replace("_", "-").removesuffix(".py"), texto)
    cell("code", "dados", '''
informado=os.environ.get("NSLKDD_TREINO")
candidatos=[Path(informado)] if informado else [Path("treino.csv"),Path("/content/treino.csv")]
DADOS=next((p.resolve() for p in candidatos if p.is_file()),None)
if DADOS is None:
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError("Coloque treino.csv nesta pasta ou defina NSLKDD_TREINO.")
    print("Envie o treino.csv oficial.")
    enviados=files.upload()
    if "treino.csv" not in enviados:
        raise FileNotFoundError("É necessário o arquivo treino.csv.")
    DADOS=Path("treino.csv").resolve()
print("Base:",DADOS.name)
''')
    cell("markdown", "checkpoint", """
## Execução reproduzível

Para preservar progresso entre sessões do Colab, monte o Drive antes de executar
e defina `NSLKDD_DESTINO` para uma pasta nele. Os checkpoints contêm previsões e
índices por linha e não devem ser publicados. A retomada verifica dados, fontes,
versões e hashes; se mudar a configuração, use outro destino.

CPU e GPU podem trabalhar em paralelo; um lock serializa os ajustes CUDA para
respeitar a memória da GPU. Os logs ficam em `temp/`. Tempos registrados são
observacionais, não um benchmark isolado de velocidade entre implementações.
""")
    cell("code", "executar", '''
subprocess.run([sys.executable,"-u",str(CODIGO/"executar_comparacao_completa.py"),
                "--dados",str(DADOS),"--destino",str(DESTINO),"--saida",str(SAIDA),
                "--base",str(BASE/"ambientes")],check=True,env=AMBIENTE)
''')
    cell("code", "diagnostico", '''
display(Markdown((SAIDA/"diagnostico.md").read_text(encoding="utf-8")))
''')
    cell("code", "graficos", '''
for nome in ("f1_todas_configuracoes.png","matrizes_confusao.png","perdas_redes.png"):
    display(Image(filename=str(SAIDA/nome)))
''')
    cell("code", "metricas", '''
import csv
from html import escape
from IPython.display import HTML
for nome in ("resultados_por_divisao.csv","paridade_svm_cpu_cuda.csv","auditoria_preprocessamento.csv"):
    linhas=list(csv.reader((SAIDA/nome).open(encoding="utf-8",newline="")))
    titulo=escape(nome)
    tabela="<table><tr>"+"".join("<th>"+escape(c)+"</th>" for c in linhas[0])+"</tr>"
    tabela+="".join("<tr>"+"".join("<td>"+escape(c)+"</td>" for c in r)+"</tr>" for r in linhas[1:])+"</table>"
    display(HTML("<details><summary>"+titulo+"</summary>"+tabela+"</details>"))
''')
    nb = dict(cells=celulas, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                         language_info=dict(name="python",version="3.12.14")), nbformat=4, nbformat_minor=5)
    destino = localizar_notebook('03_comparacao_completa_ordem_professora_colab.ipynb')
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    print(destino)
    return destino


if __name__ == "__main__":
    gerar()
