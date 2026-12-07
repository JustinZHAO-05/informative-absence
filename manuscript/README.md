# Manuscript

The article and Supplement are standalone LaTeX documents. From this directory, compile each file twice.

```sh
pdflatex -halt-on-error 01-article.tex
pdflatex -halt-on-error 01-article.tex
pdflatex -halt-on-error 02-supplement.tex
pdflatex -halt-on-error 02-supplement.tex
```

The figure files reproduce the final layouts. The cropped illustration assets are credited within the article. [Data sources and licensing](../DATA.md).
