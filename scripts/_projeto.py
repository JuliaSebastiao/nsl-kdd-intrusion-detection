"""Localização dos arquivos mantidos no repositório; não entra nos notebooks."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SRC = RAIZ / 'src'
SCRIPTS = RAIZ / 'scripts'
REQUISITOS_CPU = RAIZ / 'requirements/treino-cpu.txt'


def fonte(nome):
    candidatos = [SRC / nome, SCRIPTS / nome]
    existentes = [p for p in candidatos if p.is_file()]
    if len(existentes) != 1:
        raise FileNotFoundError(f'Esperada uma fonte para {nome}: {existentes}')
    return existentes[0]


def notebook(nome):
    if nome.startswith('01_'):
        pasta = 'etapa1'
    elif nome.startswith('02_'):
        pasta = 'etapa2'
    elif nome.startswith('04_'):
        pasta = 'etapa4'
    elif nome in ('03_comparacao_completa_ordem_professora_colab.ipynb',
                  '03_preprocessamento_ordenado_colab.ipynb'):
        pasta = 'etapa3'
    elif nome.startswith('03_'):
        pasta = 'etapa3/historico'
    else:
        raise ValueError(f'Notebook sem etapa conhecida: {nome}')
    return RAIZ / 'notebooks' / pasta / nome
