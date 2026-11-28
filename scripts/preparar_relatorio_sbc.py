from pathlib import Path
import argparse,csv,json,shutil,subprocess

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/relatorio_sbc'
def ler(nome):
    with (ROOT/nome).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def num(v,n=4):return f'{float(v):.{n}f}'.replace('.',',')
def pct(v):return num(float(v)*100,2)+r'\%'
nomes={'rf':'Random Forest','rf_pesos':'RF com pesos','pytorch_cuda':'RN PyTorch CUDA',
       'mlp_profunda':'MLP profunda','mlp_pequena':'MLP pequena','svm_rbf_cpu':'SVM RBF CPU',
       'svm_rbf_cuda':'SVM RBF CUDA','svm_linear':'SVM linear CPU'}
tecnicas={'rf_referencia':'RF: referência aprovada','rf_sem_balanceamento':'RF: sem balanceamento',
 'rf_subamostragem':'RF: subamostragem 0,5','rf_outliers_z3':'RF: outliers Z-score 3',
 'rf_outliers_iqr':'RF: outliers IQR 1,5','rf_intervalos_uniformes':'RF: intervalos uniformes',
 'rf_intervalos_quantis':'RF: intervalos por quantis','rf_codigos_inteiros':'RF: códigos inteiros',
 'rf_sem_escala':'RF: sem escala','rf_minmax':'RF: Min-Max','rf_escala_robusta':'RF: escala robusta',
 'rf_pca60':'RF: PCA 60','rf_filtro60':'RF: ANOVA 60','rf_enn3':'RF: ENN 3',
 'rf_todas_etapas':'RF: oito técnicas ativas','mlp_zscore':'MLP: Z-score','mlp_minmax':'MLP: Min-Max',
 'mlp_robusta':'MLP: escala robusta','mlp_nenhuma':'MLP: sem escala'}

def preparar(compilar=False):
    comparacao=ler('output/comparacao_completa/comparacao_modelos.csv')
    pre=[r for r in ler('output/preprocessamento_ordenado/comparacao.csv') if r['protocolo']=='slide']
    tab_pre='\n'.join(tecnicas[r['configuracao']]+' & '+num(r['f1_macro_media'])+' & '+pct(r['recall_anomaly_media'])+r' \\' for r in pre)
    tab_modelos='\n'.join(nomes[r['modelo']]+' & '+('Over 0,5' if r['preparo']=='over' else 'Sem')+' & '+num(r['f1_macro_media'])+r' $\pm$ '+num(r['f1_macro_desvio'])+' & '+pct(r['precision_anomaly_media'])+' & '+pct(r['recall_anomaly_media'])+r' \\' for r in comparacao)
    tabelas=DEST/'tabelas';tabelas.mkdir(parents=True,exist_ok=True)
    def tabular(colunas,cabecalho,linhas):
        return ('\\begin{tabular}{'+colunas+'}\n\\toprule\n'+cabecalho+r' \\'+'\n\\midrule\n'+linhas+
                '\n\\bottomrule\n\\end{tabular}\n')
    (tabelas/'preprocessamento.tex').write_text(tabular('@{}lcc@{}',
        'Alteração da referência & F1-macro & Recall de anomaly',tab_pre),encoding='utf-8')
    (tabelas/'modelos.tex').write_text(tabular('@{}llcrr@{}',
        r'Modelo & Amostragem & F1-macro $\pm$ s & Precisão A & Recall A',tab_modelos),encoding='utf-8')
    (DEST/'importancia_permutacao.png').write_bytes((ROOT/'output/etapa4/importancia_permutacao.png').read_bytes())
    print('Tabelas atualizadas:',len(pre),'alternativas e',len(comparacao),'configurações de modelos.')
    if compilar:
        build=ROOT/'temp/pdfs/sbc_organizado';build.mkdir(parents=True,exist_ok=True)
        subprocess.run(['tectonic','--untrusted','--keep-logs','--outdir',str(build),str(DEST/'relatorio_final_sbc.tex')],check=True,cwd=ROOT)
        saida=ROOT/'output/pdf/relatorio_final.pdf'
        shutil.copyfile(build/'relatorio_final_sbc.pdf',saida)
        print('Relatório gerado:',saida)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Atualiza tabelas do artigo SBC a partir dos agregados públicos.')
    parser.add_argument('--compilar',action='store_true',help='Compila com Tectonic e atualiza a prévia PDF.')
    preparar(parser.parse_args().compilar)
