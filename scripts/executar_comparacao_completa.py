"""Orquestra a comparação; instalações opcionais ficam em temp/, sem alterar o runtime.

O caminho Linux prepara ambientes separados para CPU, cuML e PyTorch. Resultados
completos podem ser reabertos em Windows sem instalar os backends CUDA novamente.
"""
import argparse
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request
import zipfile

PINS_CPU = ["numpy==2.5.4", "pandas==3.0.1", "scipy==1.18.1",
            "scikit-learn==1.7.2", "imbalanced-learn==0.14.1", "joblib==1.6.0",
            "threadpoolctl==3.8.0", "sklearn-compat==0.1.6", "matplotlib==3.10.8"]
MODELOS = ("rf", "rf_pesos", "svm_linear", "svm_rbf_cpu", "svm_rbf_cuda",
           "mlp_pequena", "mlp_profunda", "pytorch_cuda")


def consultar(python, ambiente):
    codigo = """import json,platform
from importlib.metadata import version,PackageNotFoundError,distribution
nomes=%r
r={}
for n in nomes:
 try:r[n]=version(n)
 except PackageNotFoundError:r[n]=None
print(json.dumps({'python':platform.python_version(),'versoes':r,
 'pastas':list(dict.fromkeys(str(distribution(n).locate_file('')) for n in nomes if r[n]))}))
""" % [p.split("==")[0] for p in PINS_CPU]
    return json.loads(subprocess.check_output([str(python), "-c", codigo], env=ambiente, text=True))


def executar(dados, destino, saida, base):
    utilitarios = Path(__file__).resolve().parent
    raiz = utilitarios if (utilitarios/"comparacao_completa_modelos.py").is_file() else utilitarios.parent/"src"
    dados, destino, saida, base = [Path(p).resolve() for p in (dados, destino, saida, base)]
    base.mkdir(parents=True, exist_ok=True)
    ambiente = os.environ.copy()
    ambiente.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                    PYTHONIOENCODING="utf-8", UV_CACHE_DIR=str(base/"uv-cache"),
                    UV_PYTHON_INSTALL_DIR=str(base/"python"), UV_LINK_MODE="copy")
    ambiente["PYTHONPATH"] = str(raiz)+os.pathsep+ambiente.get("PYTHONPATH", "")

    def uv():
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
            raise RuntimeError("Para treinar CUDA, execute no Colab com GPU ou Linux x86_64. "
                               "No Windows, use os workers locais CPU/PyTorch e cuML via WSL2.")
        arquivo = base/"uv"
        if not arquivo.exists():
            with urllib.request.urlopen("https://pypi.org/pypi/uv/0.13.10/json") as r:
                info = json.load(r)
            wheel = next(w for w in info["urls"] if w["filename"].endswith(".whl")
                         and "manylinux" in w["filename"] and "x86_64" in w["filename"])
            with urllib.request.urlopen(wheel["url"]) as r:
                conteudo = r.read()
            if hashlib.sha256(conteudo).hexdigest() != wheel["digests"]["sha256"]:
                raise ValueError("Download de uv não confere com o SHA256 do PyPI")
            with zipfile.ZipFile(io.BytesIO(conteudo)) as z:
                membro = next(n for n in z.namelist() if n.endswith("/uv"))
                arquivo.write_bytes(z.read(membro))
            arquivo.chmod(0o755)
        return str(arquivo)

    def criar_ambiente(nome, pacotes, extras=()):
        gestor = uv()
        subprocess.run([gestor, "python", "install", "3.12.14"], check=True, env=ambiente)
        pasta = base/nome
        python = pasta/"bin/python"
        if not python.exists():
            subprocess.run([gestor, "venv", "--python", "3.12.14", str(pasta)], check=True, env=ambiente)
        # PYTHONPATH do ambiente CPU não interfere no resolvedor do ambiente GPU.
        subprocess.run([gestor, "pip", "install", "--python", str(python), *extras, *pacotes],
                       check=True, env=ambiente)
        return python

    cpu = Path(sys.executable)
    estado = consultar(cpu, ambiente)
    if estado["python"] != "3.12.14" or any(estado["versoes"][p.split("==")[0]] != p.split("==")[1]
                                          for p in PINS_CPU):
        cpu = criar_ambiente("cpu", PINS_CPU)
        # Não misturar bibliotecas do kernel com as instaladas no ambiente isolado.
        ambiente["PYTHONPATH"] = str(raiz)
        estado = consultar(cpu, ambiente)
    comando = [str(cpu), "-u", str(raiz/"comparacao_completa_modelos.py")]
    subprocess.run([*comando, "--acao", "preparar", "--dados", str(dados),
                    "--destino", str(destino)], check=True, env=ambiente)
    mf = json.loads((destino/"manifesto.json").read_text(encoding="utf-8"))

    def pendentes(modelos):
        return [f"{m}_{a['preparo']}_fold{a['fold']}" for a in mf["assets"] for m in modelos
                if not (m == "rf_pesos" and a["preparo"] != "sem")
                and not (destino/"resultados"/f"{m}_{a['preparo']}_fold{a['fold']}.json").exists()]

    tarefas = []
    def adicionar(nome, cmd, env):
        log = base/(nome+".log")
        arquivo = log.open("a", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=raiz, env=env, stdout=arquivo, stderr=subprocess.STDOUT)
        tarefas.append((nome, p, arquivo, log))

    cpu_modelos = [m for m in MODELOS if m not in ("pytorch_cuda", "svm_rbf_cuda")]
    if pendentes(cpu_modelos):
        adicionar("cpu", [*comando, "--acao", "worker", "--destino", str(destino),
                           "--modelos", *cpu_modelos], ambiente)
    try:
        if pendentes(["svm_rbf_cuda", "pytorch_cuda"]):
            if platform.system() != "Linux":
                raise RuntimeError("Há ajustes CUDA pendentes. Execute este notebook no Colab com GPU.")
            driver = ctypes.CDLL("libcuda.so.1")
            versao = ctypes.c_int()
            if driver.cuInit(0) != 0 or driver.cuDriverGetVersion(ctypes.byref(versao)) != 0:
                raise RuntimeError("Selecione uma GPU NVIDIA no ambiente de execução do Colab.")
            if versao.value < 12000:
                raise RuntimeError("O driver deve oferecer CUDA 12 ou posterior.")
            major = 13 if versao.value >= 13000 else 12
            if pendentes(["svm_rbf_cuda"]):
                cuml = criar_ambiente("cuml", [f"cuml-cu{major}==26.10.0",
                                             f"cupy-cuda{major}x[ctk]==14.2.0"])
                env_cuml = {**ambiente, "PYTHONPATH": str(raiz),
                            "CUDA_CACHE_PATH": str(base/"cuda-cache"),
                            "CUPY_CACHE_DIR": str(base/"cupy-cache")}
                adicionar("svm_cuda", [str(cuml), "-u", str(raiz/"svm_cuda_comparacao_completa.py"),
                                       "--destino", str(destino)], env_cuml)
            if pendentes(["pytorch_cuda"]):
                torch = criar_ambiente("torch", ["torch==2.10.0"],
                                      ["--index-url", "https://download.pytorch.org/whl/cu126"])
                env_torch = {**ambiente, "PYTHONPATH": os.pathsep.join([str(raiz), *estado["pastas"]])}
                adicionar("pytorch_cuda", [str(torch), "-u", str(raiz/"comparacao_completa_modelos.py"),
                                          "--acao", "worker", "--destino", str(destino),
                                          "--modelos", "pytorch_cuda"], env_torch)
        ultima = None
        while any(p.poll() is None for _, p, _, _ in tarefas):
            contagem = 75-len(pendentes(MODELOS))
            if contagem != ultima:
                print(f"Ajustes concluídos: {contagem}/75", flush=True)
                ultima = contagem
            time.sleep(5)
        erros = [(nome, str(log)) for nome, p, _, log in tarefas if p.returncode != 0]
        if erros:
            for nome, log in erros:
                print(nome, Path(log).read_text(encoding="utf-8", errors="replace")[-5000:])
            raise RuntimeError(f"Falha em um backend: {erros}")
    finally:
        for _, p, arquivo, _ in tarefas:
            if p.poll() is None:
                p.terminate()
                p.wait()
            arquivo.close()
    if pendentes(MODELOS):
        raise RuntimeError("A comparação está incompleta; nenhum resultado parcial será publicado.")
    # Revalida dados/fontes e hashes dos arquivos numéricos antes de agregar caches.
    subprocess.run([*comando, "--acao", "preparar", "--dados", str(dados),
                    "--destino", str(destino)], check=True, env=ambiente)
    subprocess.run([str(cpu), str(utilitarios/"verificar_comparacao_completa.py"),
                    "--dados", str(dados), "--destino", str(destino)], check=True, env=ambiente)
    subprocess.run([*comando, "--acao", "resumir", "--destino", str(destino),
                    "--saida", str(saida)], check=True, env=ambiente)
    subprocess.run([str(cpu), str(utilitarios/"relatar_comparacao_completa.py"),
                    "--destino", str(destino), "--saida", str(saida)], check=True, env=ambiente)
    print("75/75 ajustes conferidos. Resultados agregados em", saida, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dados", required=True)
    p.add_argument("--destino", default="temp/comparacao_completa")
    p.add_argument("--saida", default="output/comparacao_completa")
    p.add_argument("--base", default="temp/ambientes_comparacao")
    a = p.parse_args()
    executar(a.dados, a.destino, a.saida, a.base)
