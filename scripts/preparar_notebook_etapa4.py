"""Reúne código de todos os modelos e produção final num notebook independente."""
import base64,json
from pathlib import Path

from scripts._projeto import RAIZ, fonte as localizar_fonte, notebook as localizar_notebook, REQUISITOS_CPU


def gerar():
    nb=json.loads((localizar_notebook('03_comparacao_completa_ordem_professora_colab.ipynb')).read_text(encoding='utf-8'))
    def cell(tipo,id,source):
        c=dict(cell_type=tipo,id=id,metadata={},source=source.strip()+'\n')
        if tipo=='code':c.update(outputs=[],execution_count=None);compile(c['source'],id,'exec')
        return c
    nb['cells'][0]=cell('markdown','introducao','''
# Entrega final: comparação dos modelos e submissão do Grupo 3

**PUC Minas · Ciência da Computação · Inteligência Artificial · 28/11/2026**

Davi Lucas Dias Morais; Gabriel Marques Fantini; Julia Nathalia Sebastião Pinto;
Thiago Tavares Willcox Noronha; Túlio Geraldo da Costa Silva.

A escolha aprovada é **Random Forest com sobreamostragem 0,5**, no protocolo de
pré-processamento da professora. Todos os modelos anteriores estão preservados
e seu código está incorporado neste notebook.

Por padrão, **Executar tudo** usa CPU, mostra os resultados comparativos registrados,
calcula a explicabilidade por validação e reajusta a RF no treino oficial para gerar
`submissao_3.csv`. Forneça **treino.csv, teste_sem_rotulo.csv e modelo_de_submissao.csv**.
Não precisa clonar o GitHub ou enviar módulos Python.

Para refazer também os 75 ajustes de todos os modelos, altere
**REFAZER_COMPARACAO=True** na próxima célula e selecione GPU no Colab.
Resultados registrados são identificados como tal e não são apresentados como novos treinos.
O teste oficial não tem gabarito; suas métricas e ranking dependem da professora.
''')
    celulas=[]
    for c in nb['cells']:
        if c['id']=='ambiente':
            s=''.join(c['source']) if isinstance(c['source'],list) else c['source']
            s=s.replace('BASE=Path("temp/notebook_comparacao_completa")','REFAZER_COMPARACAO=False\nBASE=Path("temp/notebook_etapa4")')
            s=s.replace('os.environ.get("NSLKDD_DESTINO","temp/comparacao_completa")','os.environ.get("NSLKDD_COMPARACAO","temp/comparacao_etapa4")')
            c=cell('code','ambiente',s)
        if c['id']=='executar':
            arquivos={f.name:base64.b64encode(f.read_bytes()).decode('ascii') for f in (RAIZ/'output/comparacao_completa').iterdir()
                      if f.suffix in ('.csv','.json','.md','.png')}
            celulas.append(cell('code','resultados-registrados',
                "import base64\nREFERENCIAS="+repr(arquivos)+"\nif not REFAZER_COMPARACAO:\n"
                "    SAIDA.mkdir(parents=True,exist_ok=True)\n"
                "    for nome,conteudo in REFERENCIAS.items():\n"
                "        (SAIDA/nome).write_bytes(base64.b64decode(conteudo))\n"
                "    print('Resultados comparativos registrados na execução de 28/11/2026: 75 ajustes, 5 folds.')\n"))
            original=''.join(c['source']) if isinstance(c['source'],list) else c['source']
            c=cell('code','executar','if REFAZER_COMPARACAO:\n'+''.join('    '+l+'\n' for l in original.splitlines()))
        celulas.append(c)
    for nome in ('etapa4_final.py','relatar_etapa4.py'):
        original=localizar_fonte(nome).read_bytes();fonte=original.decode('utf-8').replace('\r\n','\n')
        if "'''" in fonte:
            s='codigo = (\n'+''.join('    '+repr(l)+'\n' for l in fonte.splitlines(keepends=True))+')\n'
        else:
            s="codigo=r'''"+fonte+"'''\n"
        if b'\r\n' in original:s+="codigo=codigo.replace('\\n','\\r\\n')\n"
        s+=f"(CODIGO/{nome!r}).write_bytes(codigo.encode('utf-8'))\n"
        celulas.append(cell('code','fonte-'+nome.replace('_','-').removesuffix('.py'),s))
    celulas.append(cell('markdown','final-metodo','''
## Treino final e explicabilidade

Os parâmetros foram escolhidos antes de ler o teste. Os oito passos mantêm a ordem
da professora e os métodos inativos continuam explícitos. A RF final usa todo o treino
oficial após limpeza e deduplicação; o teste mantém cada ID e todas as suas linhas.

A importância por redução de impureza segue o notebook de RF da matéria. Como
complemento, a permutação usa apenas validação interna: cinco folds e três repetições,
agrupando as dummies do mesmo atributo. Não há seleção posterior de colunas.
'''))
    celulas.append(cell('code','ambiente-cpu-final','''
from importlib.metadata import version,PackageNotFoundError
PINS=["numpy==2.5.4","pandas==3.0.1","scipy==1.18.1","scikit-learn==1.7.2",
      "imbalanced-learn==0.14.1","joblib==1.6.0","threadpoolctl==3.8.0",
      "sklearn-compat==0.1.6","matplotlib==3.10.8"]
PYTHON_FINAL=sys.executable
def obter(n):
    try:return version(n)
    except PackageNotFoundError:return None
if sys.version_info[:3]!=(3,12,14) or any(obter(p.split('==')[0])!=p.split('==')[1] for p in PINS):
    import hashlib,io,platform,urllib.request,zipfile
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError('Use o Colab ou Python 3.12.14 com requirements/reproducao.txt.')
    UV=BASE/'uv';AMBIENTE.update(UV_CACHE_DIR=str(BASE/'uv-cache'),UV_PYTHON_INSTALL_DIR=str(BASE/'python'),UV_LINK_MODE='copy')
    if not UV.exists():
        with urllib.request.urlopen('https://pypi.org/pypi/uv/0.13.10/json') as r:info=json.load(r)
        wheel=next(w for w in info['urls'] if w['filename'].endswith('.whl') and 'manylinux' in w['filename'] and 'x86_64' in w['filename'])
        with urllib.request.urlopen(wheel['url']) as r:conteudo=r.read()
        assert hashlib.sha256(conteudo).hexdigest()==wheel['digests']['sha256']
        with zipfile.ZipFile(io.BytesIO(conteudo)) as z:UV.write_bytes(z.read(next(n for n in z.namelist() if n.endswith('/uv'))))
        UV.chmod(0o755)
    subprocess.run([str(UV),'python','install','3.12.14'],check=True,env=AMBIENTE)
    VENV=BASE/'cpu';PYTHON_FINAL=str(VENV/'bin/python')
    if not Path(PYTHON_FINAL).exists():subprocess.run([str(UV),'venv','--python','3.12.14',str(VENV)],check=True,env=AMBIENTE)
    subprocess.run([str(UV),'pip','install','--python',PYTHON_FINAL,*PINS],check=True,env=AMBIENTE)
    AMBIENTE['PYTHONPATH']=str(CODIGO)
FINAL=Path(os.environ.get('NSLKDD_DESTINO_ETAPA4','temp/etapa4')).resolve()
SAIDA_FINAL=FINAL/'resumo'
ARQUIVO=FINAL/'submissao_3.csv'
'''))
    celulas.append(cell('code','explicabilidade','''
subprocess.run([PYTHON_FINAL,'-u',str(CODIGO/'etapa4_final.py'),'--acao','explicar',
                '--treino',str(DADOS),'--destino',str(FINAL),'--saida',str(SAIDA_FINAL)],check=True,env=AMBIENTE)
'''))
    celulas.append(cell('code','arquivos-teste','''
def obter_arquivo(nome,variavel):
    informado=os.environ.get(variavel)
    caminhos=[Path(informado)] if informado else [Path(nome),Path('/content')/nome]
    encontrado=next((p.resolve() for p in caminhos if p.is_file()),None)
    if encontrado is not None:return encontrado
    try:from google.colab import files
    except ImportError:raise FileNotFoundError('Forneça '+nome+' ou defina '+variavel)
    print('Envie '+nome+' (pode selecionar os dois arquivos finais juntos).')
    files.upload()
    if not Path(nome).is_file():raise FileNotFoundError(nome)
    return Path(nome).resolve()
TESTE=obter_arquivo('teste_sem_rotulo.csv','NSLKDD_TESTE')
MODELO=obter_arquivo('modelo_de_submissao.csv','NSLKDD_MODELO_SUBMISSAO')
'''))
    celulas.append(cell('code','treino-final','''
subprocess.run([PYTHON_FINAL,'-u',str(CODIGO/'etapa4_final.py'),'--acao','final',
                '--treino',str(DADOS),'--teste',str(TESTE),'--modelo-submissao',str(MODELO),
                '--destino',str(FINAL),'--saida',str(SAIDA_FINAL),'--arquivo',str(ARQUIVO)],check=True,env=AMBIENTE)
subprocess.run([PYTHON_FINAL,str(CODIGO/'relatar_etapa4.py'),'--saida',str(SAIDA_FINAL)],check=True,env=AMBIENTE)
display(Markdown((SAIDA_FINAL/'diagnostico.md').read_text(encoding='utf-8')))
for nome in ('importancia_permutacao.png','importancia_mdi.png'):display(Image(filename=str(SAIDA_FINAL/nome)))
'''))
    celulas.append(cell('code','submissao','''
from hashlib import sha256
from IPython.display import FileLink
registro=json.loads((SAIDA_FINAL/'manifesto_final.json').read_text(encoding='utf-8'))
assert sha256(ARQUIVO.read_bytes()).hexdigest()==registro['submissao']['sha256']
print('Arquivo validado:',ARQUIVO.name,'| Linhas:',registro['submissao']['linhas'])
print('SHA256:',registro['submissao']['sha256'])
display(FileLink(str(ARQUIVO)))
# No Colab, se o link acima não abrir, execute: files.download(str(ARQUIVO))
'''))
    nb['cells']=celulas
    for c in celulas:
        if c['cell_type']=='code':compile(''.join(c['source']) if isinstance(c['source'],list) else c['source'],c['id'],'exec')
    arquivo=localizar_notebook('04_entrega_final_colab.ipynb')
    arquivo.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(arquivo)


if __name__=='__main__':gerar()
