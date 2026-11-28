"""Exclusao mutua para ajustes que compartilham a mesma GPU Windows/WSL."""
from contextlib import contextmanager
import json,os,time
from pathlib import Path

@contextmanager
def reservar_gpu(pasta,job,timeout=3600):
    arquivo=Path(pasta)/"gpu.lock"
    inicio=time.monotonic()
    while True:
        try:
            with arquivo.open("x",encoding="utf-8") as f:
                json.dump({"pid":os.getpid(),"job":job,"inicio":time.time()},f)
            break
        except FileExistsError:
            if time.monotonic()-inicio>timeout:
                raise TimeoutError("GPU reservada; verificar processo proprietario antes de remover o lock")
            time.sleep(1)
    try:
        yield
    finally:
        arquivo.unlink()
