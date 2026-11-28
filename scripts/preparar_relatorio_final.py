"""Relatório acadêmico de cinco páginas, com tabelas de todas as candidatas.

Lê apenas agregados públicos. PDF é gerado pelo runtime documental (reportlab).
"""
import csv,json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER,TA_JUSTIFY,TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image

from scripts._projeto import RAIZ as ROOT
REPO='https://github.com/JuliaSebastiao/nsl-kdd-intrusion-detection'
NOMES={'rf':'Random Forest','rf_pesos':'RF com pesos','pytorch_cuda':'RN PyTorch CUDA',
       'mlp_profunda':'MLP profunda','mlp_pequena':'MLP pequena','svm_rbf_cpu':'SVM RBF CPU',
       'svm_rbf_cuda':'SVM RBF CUDA','svm_linear':'SVM linear CPU'}
TECNICAS={'rf_referencia':'RF: referência aprovada','rf_sem_balanceamento':'RF: sem balanceamento',
 'rf_subamostragem':'RF: subamostragem 0,5','rf_outliers_z3':'RF: outliers Z-score 3',
 'rf_outliers_iqr':'RF: outliers IQR 1,5','rf_intervalos_uniformes':'RF: 5 intervalos uniformes',
 'rf_intervalos_quantis':'RF: 5 intervalos por quantis','rf_codigos_inteiros':'RF: códigos inteiros',
 'rf_sem_escala':'RF: sem escala','rf_minmax':'RF: Min-Max','rf_escala_robusta':'RF: escala robusta',
 'rf_pca60':'RF: PCA 60','rf_filtro60':'RF: ANOVA 60','rf_enn3':'RF: ENN 3',
 'rf_todas_etapas':'RF: oito técnicas ativas','mlp_zscore':'MLP: Z-score','mlp_minmax':'MLP: Min-Max',
 'mlp_robusta':'MLP: escala robusta','mlp_nenhuma':'MLP: sem escala'}


def gerar():
    for n,f in [('TimesDoc','times.ttf'),('TimesDoc-Bold','timesbd.ttf'),('TimesDoc-Italic','timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(n,str(Path('C:/Windows/Fonts')/f)))
    pdfmetrics.registerFontFamily('TimesDoc',normal='TimesDoc',bold='TimesDoc-Bold',italic='TimesDoc-Italic',boldItalic='TimesDoc-Bold')
    body=ParagraphStyle('corpo',fontName='TimesDoc',fontSize=12,leading=14.4,alignment=TA_JUSTIFY,spaceAfter=7)
    small=ParagraphStyle('pequeno',parent=body,fontSize=10,leading=12,spaceAfter=5)
    tiny=ParagraphStyle('tabela',parent=small,fontSize=9.3,leading=10.8,spaceAfter=0,alignment=TA_LEFT)
    heading=ParagraphStyle('titulo-secao',parent=body,fontName='TimesDoc-Bold',fontSize=12,leading=15,spaceBefore=5,spaceAfter=9)
    titulo=ParagraphStyle('titulo',parent=heading,fontSize=16,leading=18.5,alignment=TA_CENTER,spaceAfter=11)
    centro=ParagraphStyle('centro',parent=body,alignment=TA_CENTER,fontSize=11,leading=13,spaceAfter=8)
    def ler(p):
        with (ROOT/p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
    comparacao=ler('output/comparacao_completa/comparacao_modelos.csv')
    preprocess=[r for r in ler('output/preprocessamento_ordenado/comparacao.csv') if r['protocolo']=='slide']
    mf=json.loads((ROOT/'output/etapa4/manifesto_final.json').read_text(encoding='utf-8'))
    importancias=ler('output/etapa4/importancia_permutacao.csv')
    rf=next(r for r in comparacao if r['modelo']=='rf' and r['preparo']=='over')
    story=[];texto=[]
    def p(s,style=body):story.append(Paragraph(s,style));texto.append(s)
    def h(s):p(s,heading)
    def pagina():story.append(PageBreak());texto.append('\n---\n')
    def tabela(headers,rows,widths):
        conteudo=[[Paragraph(escape(str(c)),tiny) for c in r] for r in [headers,*rows]]
        t=Table(conteudo,colWidths=widths,repeatRows=1,hAlign='CENTER')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9edf0')),
            ('LINEBELOW',(0,0),(-1,0),.65,colors.HexColor('#465968')),
            ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#465968')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
            ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),2.5),
            ('BOTTOMPADDING',(0,0),(-1,-1),2.5),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7f8')])]))
        story.append(t);story.append(Spacer(1,7))
        texto.append(' | '.join(headers));texto.extend(' | '.join(str(v) for v in r) for r in rows)
    def num(v,n=4):return f'{float(v):.{n}f}'.replace('.',',')
    def pct(v):return f'{float(v)*100:.2f}%'.replace('.',',')
    def link(rotulo,url):return f'<link href="{escape(url)}" color="#174a73"><u>{rotulo}</u></link>'
    p('Detecção de intrusão em redes:<br/>pré-processamento, comparação de modelos e solução final',titulo)
    p('Davi Lucas Dias Morais · Gabriel Marques Fantini<br/>Julia Nathalia Sebastião Pinto · Thiago Tavares Willcox Noronha<br/>Túlio Geraldo da Costa Silva',centro)
    p('Pontifícia Universidade Católica de Minas Gerais<br/>Ciência da Computação - Belo Horizonte<br/>Inteligência Artificial · Prof.ª Cristiane Neri Nobre · Grupo 3 · 28/11/2026',centro)
    p('<b>Resumo.</b> Comparamos técnicas de pré-processamento e três famílias de classificadores na base oficial da competição. '
      'A ordem orientada em aula foi aplicada com ajuste exclusivo no treino e transformações na validação. '
      'Após deduplicação, 58.468 registros foram avaliados em cinco folds por grupos. A reavaliação de todos os modelos '
      'produziu 75 ajustes; a Random Forest com sobreamostragem obteve F1-macro médio de 0,8636 ± 0,0051. '
      'A configuração foi aprovada para o treino final e a geração de 24.333 previsões. A explicabilidade utiliza importância '
      'por impureza e permutação na validação. O desempenho no teste oficial depende do gabarito da professora.',small)
    p('<b>Abstract.</b> We compare preprocessing strategies and three classifier families on the official intrusion-detection dataset. '
      'Transformations are fitted only on training folds. Grouped five-fold validation covers 58,468 deduplicated records. '
      'Among 75 fits, Random Forest with random oversampling achieved a mean macro-F1 of 0.8636 ± 0.0051. '
      'The selected pipeline generates 24,333 test predictions. Feature importance is assessed on validation data; '
      'official test scores remain unavailable.',small)
    h('1. Objetivo, dados e protocolo de avaliação')
    p('O objetivo é comparar escolhas de preparação e classificação com F1-macro, evitando que o desbalanceamento seja '
      'ocultado pela acurácia [1]. O treino oficial contém 69.833 registros: 65.754 normais e 4.079 anomalias. '
      'O teste oficial contém 24.333 IDs e não disponibiliza a classe. A divisão oficial entre arquivos foi preservada.')
    p('Aplicamos regras fixas de limpeza e deduplicação às entradas C corrigidas mais classe antes da validação: '
      'restam 54.949 normais e 3.519 anomalias. Rótulos conflitantes são preservados. '
      'Usamos StratifiedGroupKFold, cinco folds, shuffle e semente 42; entradas iguais não cruzam treino e validação. '
      'Cada registro recebe uma previsão de validação por configuração. Os folds internos não substituem o teste oficial.',small)
    p('A avaliação é exploratória: o treino já foi consultado no desenvolvimento. Os hiperparâmetros desta rodada foram '
      'fixados antes da execução. Desvios entre folds são descritivos; não demonstram superioridade estatística.',small)
    pagina()
    h('2. Pré-processamento: ordem, alternativas e justificativas')
    p('Após a limpeza fixa, o fluxo é: outliers, imputação, discretização, codificação, normalização, redução de atributos, '
      'seleção de instâncias, balanceamento e classificador [2]. Limites, estatísticas, categorias e projeções são aprendidos '
      'no treino. A validação/teste recebe somente transform, na mesma ordem; não remove outliers, instâncias ou duplicatas '
      'e não sofre balanceamento.',small)
    p('A versão C mantém 40 atributos: excluímos a constante num_outbound_cmds, cinco derivados redundantes e três sinais '
      'de origem não confirmada (score_ids_legado, tipo_alerta_soc e tempo_resposta_analista_min). A associação com a classe '
      'foi investigada, mas não prova vazamento; a exclusão destes três sinais é conservadora. Espaços/caixa nominais são '
      'corrigidos; bytes/duração negativos e taxas fora do domínio viram ausências. Conflitos de classe permanecem.',small)
    tabela(['Alteração da referência','F1-macro','Recall anomaly'],
      [[TECNICAS[r['configuracao']],num(r['f1_macro_media']),pct(r['recall_anomaly_media'])] for r in preprocess],
      [9.0*cm,2.8*cm,3.2*cm])
    p('<b>Tabela 1.</b> Médias em cinco folds da população de 58.468 registros. A referência RF usa mediana, ausência '
      'categórica, one-hot, Z-score e oversampling 0,5; a MLP de referência tem 16 neurônios e 120 épocas. Cada linha altera '
      'um fator, exceto a configuração com oito técnicas. PCA e ANOVA usam até 60 entradas; ENN usa três vizinhos; '
      'discretização usa cinco intervalos.',small)
    p('Mantivemos extremos: IQR retirou 69,77% das anomalias somadas nos treinos dos folds e piorou o F1; Z-score 3 não '
      'superou a referência. PCA, ANOVA, ENN e discretização também não melhoraram sua média. Os dois balanceamentos '
      'foram comparados: oversampling 0,5 superou undersampling 0,5 e ausência de balanceamento para a RF.',small)
    p('A mediana é uma referência simples e robusta. No estudo histórico com árvore, KNN atingiu 0,8570 versus 0,8543 '
      'da mediana; esse ganho não é automaticamente transferível à RF. One-hot evita impor ordem às categorias de service '
      '(67 categorias no diagnóstico), e categorias novas são ignoradas sem alterar as colunas. Z-score permanece como '
      'referência comum, com benefício claro nas redes; as escalas da RF ficaram praticamente empatadas. '
      'Os resultados históricos completos estão no GitHub e pertencem a outra população/protocolo.',small)
    pagina()
    h('3. Comparação completa dos classificadores')
    p('Comparamos três famílias: Random Forest, SVM e redes neurais. Há oito implementações/controles e 15 configurações: '
      'sete em duas versões de amostragem, mais RF ponderada. Todas usam as mesmas matrizes por fold/versão, conferidas '
      'por SHA256. São 75 ajustes, com validação idêntica entre as versões sem/com oversampling.',small)
    tabela(['Modelo','Amostragem','F1-macro ± s','Precisão A','Recall A'],
      [[NOMES[r['modelo']], 'Over 0,5' if r['preparo']=='over' else 'Sem',
        num(r['f1_macro_media'])+' ± '+num(r['f1_macro_desvio']),pct(r['precision_anomaly_media']),pct(r['recall_anomaly_media'])]
        for r in comparacao],[4.0*cm,2.2*cm,3.4*cm,2.7*cm,2.7*cm])
    p('<b>Tabela 2.</b> Todas as 15 configurações reavaliadas no protocolo da professora. A = anomaly. Valores são médias '
      'por fold; s é o desvio amostral. CPU/CUDA são implementações da SVM, e as redes são arquiteturas da mesma família.',small)
    p('<b>Parâmetros.</b> RF: 100 árvores, Gini, sqrt, folha mínima 2 e profundidade livre; controle ponderado: '
      'balanced_subsample. SVM linear: C=0,1, dual=False, tolerância 1e-4 e limite 100.000. RBF: C=10, tolerância 1e-3, '
      'max_iter=-1, float64 e gamma calculado no treino, idêntico nos dois backends. MLPs: (16,) e (64,32,16); '
      'PyTorch: (128,64,32,16), dropout 0,15 e BCE. Redes usam ReLU, Adam, lotes 512 e 120 épocas completas, '
      'com retropropagação.',small)
    p('A SVM CUDA executou diretamente cuML no Ubuntu WSL2, na RTX 2050, sem fallback CPU. Os dez ajustes tiveram '
      'sucesso do otimizador; CPU e CUDA diferiram em uma previsão ao todo. PyTorch também usou a GPU. '
      'Tempos registrados são observacionais, com processos concorrentes e lock para serializar GPU.',small)
    p('A RF com oversampling teve a maior média. A diferença para a RF ponderada foi 0,0019; foram 17 anomalias '
      'detectadas a mais e seis falsos alarmes a menos nesta rodada. A rede PyTorch obteve seu melhor F1 sem '
      'sobreamostragem. Portanto, balancear não foi considerado automaticamente vantajoso para todo classificador.',small)
    pagina()
    h('4. Modelo escolhido, métricas e explicabilidade')
    p('A equipe aprovou a RF com sobreamostragem por sua maior média de F1-macro e pelo compromisso entre precisão '
      'e recuperação de anomalias. Essa escolha não implica que ela seja superior para todos os hiperparâmetros ou bases.',small)
    tabela(['Métrica na validação interna','Resultado'],[
      ['F1-macro médio ± desvio',num(rf['f1_macro_media'],6)+' ± '+num(rf['f1_macro_desvio'],6)],
      ['Precisão / recall / F1 de anomaly',pct(rf['precision_anomaly_media'])+' / '+pct(rf['recall_anomaly_media'])+' / '+num(rf['f1-score_anomaly_media'])],
      ['Acurácia / acurácia balanceada',pct(rf['acuracia_media'])+' / '+pct(rf['acuracia_balanceada_media'])],
      ['ROC-AUC / average precision / MCC',num(rf['roc_auc_media'])+' / '+num(rf['average_precision_media'])+' / '+num(rf['mcc_media'])],
      ['Matriz somada: TN / FP / FN / TP','53.881 / 1.068 / 801 / 2.718'],
      ['FPR / FNR da matriz somada',pct(1068/54949)+' / '+pct(801/3519)]],[8.5*cm,6.5*cm])
    p('<b>Tabela 3.</b> Médias por fold, exceto matriz e taxas explicitamente calculadas da soma. '
      'Cada registro foi avaliado uma vez. As métricas por classe e fold, inclusive especificidade e valor preditivo '
      'negativo, estão nos CSVs públicos.',small)
    story.append(Image(str(ROOT/'output/etapa4/importancia_permutacao.png'),width=15*cm,height=8.33*cm))
    p('<b>Figura 1.</b> Queda média de F1-macro ao permutar um atributo original na validação: cinco folds e três '
      'repetições, 600 avaliações. As dummies da mesma coluna são permutadas juntas. Cada RF é ajustada só no treino '
      'e reproduz a referência daquele fold. A análise não usa o teste oficial.',small)
    principais=', '.join(r['atributo'] for r in importancias[:4])
    p('Os maiores efeitos de permutação foram observados em '+principais+'. A importância por redução de impureza '
      'do modelo final também foi registrada, conforme o notebook Random_Forest.ipynb [2]. Como ela pode favorecer '
      'alta cardinalidade, a permutação em validação é o complemento principal [3]. As importâncias são específicas '
      'do modelo, podem ser diluídas por correlação e não têm interpretação causal. Não selecionamos atributos '
      'novamente a partir delas.',small)
    pagina()
    h('5. Treino final, reprodução e entrega')
    p('O pipeline escolhido foi reajustado em todo o treino oficial, mantendo a limpeza e a deduplicação aprovadas. '
      'Dos 69.833 registros originais, 58.468 únicos foram usados; o oversampling gerou 82.423 exemplos '
      '(54.949 normais e 27.474 anomalias). A RF final tem '+str(mf['atributos_codificados'])+' entradas codificadas. '
      'A ordem oficial dos arquivos não foi alterada para criar outro conjunto de teste.')
    p('No teste, ID foi excluído das entradas e preservado para a submissão. As mesmas regras fixas foram aplicadas '
      'antes de imputação, codificação e escala por transform, sem fit, remoção de linhas ou balanceamento. '
      'O CSV contém 24.333 linhas, cabeçalho id,class_prevista, IDs idênticos e na mesma ordem. Foram previstas '
      '23.135 instâncias normais e 1.198 anomalias; essas contagens não medem qualidade.')
    p('<b>O F1-macro, a precisão, o recall e o ranking do teste oficial ainda não são conhecidos.</b> '
      'Dependem da avaliação da professora com o gabarito [1]. Não usamos rótulos inferidos como verdade nem '
      'reajustamos o modelo a partir da distribuição das previsões.')
    p('<b>Reprodução.</b> O notebook 04 incorpora as funções e gera submissao_3.csv com os três arquivos oficiais. '
      'Por padrão mostra os agregados registrados dos concorrentes e executa a etapa final em CPU. Ativar '
      'REFAZER_COMPARACAO refaz os 75 ajustes e exige GPU; o notebook 03 permanece dedicado à comparação integral. '
      'Os notebooks 01, 02 e do estudo de ordem preservam as análises e alternativas anteriores.',small)
    p('O GitHub contém os códigos, notebooks, resultados agregados, gráficos e decisões de <b>todos os modelos</b>. '
      'As bases, modelos serializados, checkpoints e previsões por ID ficam fora do Git. '
      'A auditoria dos 75 ajustes verificou hashes, grupos, cobertura, épocas e F1 recalculado das matrizes. '
      'A submissão é validada por cabeçalho, IDs, ordem, ausência de vazios e classes permitidas.',small)
    p(link('GitHub do projeto',REPO)+'<br/>'+link('Notebook final no GitHub',REPO+'/blob/main/entrega/etapa4/04_entrega_final_colab.ipynb')+
      '<br/>'+link('Abrir a entrega final no Colab','https://colab.research.google.com/github/JuliaSebastiao/nsl-kdd-intrusion-detection/blob/main/entrega/etapa4/04_entrega_final_colab.ipynb')+
      '<br/>'+link('Comparação completa dos modelos',REPO+'/blob/main/entrega/etapa3/03_comparacao_completa_ordem_professora_colab.ipynb'),small)
    hashsub=mf['submissao']['sha256']
    p('<b>SHA256 de submissao_3.csv:</b><br/>'+hashsub[:32]+'<br/>'+hashsub[32:],small)
    h('Referências e declaração de apoio')
    p('[1] NOBRE, C. N. <i>Trabalho em Competição: Detecção de Intrusão em Redes.</i> Enunciado e arquivos oficiais do Canvas. PUC Minas, 2026.<br/>'
      '[2] Material da disciplina de Inteligência Artificial. Partes 3 a 9 de pré-processamento; '
      '<i>Random_Forest.ipynb, CrossValidationAD_RF.ipynb</i> e <i>RNA.ipynb</i>. PUC Minas, 2026.<br/>'
      '[3] SCIKIT-LEARN. '+link('Permutation feature importance','https://scikit-learn.org/stable/modules/permutation_importance.html')+
      '. Documentação oficial, consultada em 28 nov. 2026.',small)
    p('<b>Declaração de uso de IA.</b> Foram utilizados Codex e Claude como ferramentas de apoio ao desenvolvimento do trabalho. '
      'Elas foram utilizadas como auxílio na implementação, depuração, verificação de reprodução e redação. As escolhas metodológicas foram discutidas com a equipe. A revisão e a entrega são de responsabilidade '
      'dos autores, conforme a declaração exigida no item 8 do enunciado.',small)
    out=ROOT/'output/pdf/historico/relatorio_final_reportlab.pdf';out.parent.mkdir(parents=True,exist_ok=True)
    def rodape(canvas,doc):
        canvas.setFont('TimesDoc',9)
        canvas.drawCentredString(A4[0]/2,1.5*cm,f'Grupo 3 - Inteligência Artificial - PUC Minas | {doc.page}')
    doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=3*cm,rightMargin=3*cm,topMargin=3.5*cm,bottomMargin=2.5*cm,
                          title='Detecção de Intrusão em Redes - Relatório Final - Grupo 3',author='Grupo 3 - PUC Minas')
    doc.build(story,onFirstPage=rodape,onLaterPages=rodape)
    fonte=ROOT/'docs/historico/relatorio_final_reportlab.md';fonte.parent.mkdir(parents=True,exist_ok=True)
    fonte.write_text('\n\n'.join(texto)+'\n',encoding='utf-8')
    from pypdf import PdfReader
    reader=PdfReader(out)
    if len(reader.pages)!=5:raise AssertionError(f'Relatório tem {len(reader.pages)} páginas; ajustar antes da entrega')
    print('RELATORIO_GERADO',out,'PAGINAS',len(reader.pages))


if __name__=='__main__':gerar()
