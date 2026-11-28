"""Mesma candidata PyTorch anterior, com historico das 120 epocas."""
import os
import numpy as np
from dados_etapa2 import SEMENTE

class RedeProfundaCUDA:
    def __init__(self,epocas=120):
        self.epocas=epocas

    def fit(self,x,y):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        import torch
        from torch import nn
        if not torch.cuda.is_available():
            raise RuntimeError("A candidata CUDA requer GPU; nenhum fallback para CPU e permitido")
        torch.manual_seed(SEMENTE)
        torch.use_deterministic_algorithms(True)
        torch.cuda.reset_peak_memory_stats()
        device=torch.device("cuda")
        gerador=torch.Generator(device=device).manual_seed(SEMENTE)
        camadas=[];entradas=x.shape[1]
        for i,n in enumerate((128,64,32,16)):
            camadas.extend((nn.Linear(entradas,n),nn.ReLU()))
            if i<3:camadas.append(nn.Dropout(.15))
            entradas=n
        camadas.append(nn.Linear(entradas,1))
        self.modelo=nn.Sequential(*camadas).to(device)
        a=torch.as_tensor(np.asarray(x,dtype=np.float32,order="C"),device=device)
        b=torch.as_tensor((np.asarray(y)=="anomaly").astype(np.float32),device=device)
        otimizador=torch.optim.Adam(self.modelo.parameters(),lr=.001,weight_decay=.0001)
        criterio=nn.BCEWithLogitsLoss()
        self.loss_curve_=[]
        self.modelo.train()
        for epoca in range(self.epocas):
            total=torch.zeros((),device=device)
            for lote in torch.randperm(len(b),generator=gerador,device=device).split(512):
                otimizador.zero_grad(set_to_none=True)
                perda=criterio(self.modelo(a[lote]).squeeze(1),b[lote])
                if not torch.isfinite(perda):raise ValueError("Perda PyTorch nao finita")
                perda.backward()
                otimizador.step()
                total+=perda.detach()*len(lote)
            self.loss_curve_.append(float(total.cpu())/len(b))
            if (epoca+1)%20==0:print(f"PyTorch epoca {epoca+1}/{self.epocas}",flush=True)
        torch.cuda.synchronize()
        self.epocas_concluidas_=len(self.loss_curve_)
        self.gpu_=torch.cuda.get_device_name(0)
        self.memoria_gpu_pico_=torch.cuda.max_memory_allocated()
        return self

    def escore_anomalia(self,x):
        import torch
        self.modelo.eval()
        with torch.inference_mode():
            a=torch.as_tensor(np.asarray(x,dtype=np.float32,order="C"),device="cuda")
            return self.modelo(a).squeeze(1).cpu().numpy()

    def predict(self,x):
        return np.where(self.escore_anomalia(x)>=0,"anomaly","normal")
