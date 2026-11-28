# Artigo no formato SBC

O texto do artigo fica em [relatorio_final_sbc.tex](relatorio_final_sbc.tex). O arquivo usa o template LaTeX da SBC, sem alterar suas margens, fontes, parágrafos, resumos e legendas.

- `sbc-template.sty`: estilo SBC, atualizado em dezembro de 2017.
- `tabelas/`: linhas das tabelas, geradas dos CSVs públicos em `output/`.
- `importancia_permutacao.png`: figura copiada do resultado de explicabilidade.

Para atualizar as tabelas e a figura, execute da raiz do projeto:

```powershell
python -m scripts.preparar_relatorio_sbc
```

Para gerar a prévia PDF com Tectonic instalado:

```powershell
python -m scripts.preparar_relatorio_sbc --compilar
```

O comando grava `output/pdf/relatorio_final.pdf`. Os intermediários ficam em `temp/pdfs/`. O relatório foi aprovado em 28/11/2026 para publicação na main.

Também é possível enviar esta pasta completa para o Overleaf e selecionar `relatorio_final_sbc.tex` como documento principal. Não é necessário enviar a base de dados.

Template: [SBC Conferences Template](https://www.overleaf.com/latex/templates/sbc-conferences-template/blbxwjwzdngr). Os e-mails dos autores foram omitidos por não terem sido informados para este trabalho.
