Elsevier CAS LaTeX template (single column, cas-sc v2.3, 2021/05/11)
====================================================================

Files
-----
main.tex               Blank article template. Replace the blue \ph{...}
                       placeholders, then delete the \ph macro from the preamble.
sample-refs.bib        Two sample BibTeX entries; replace with your references.
cas-sc.cls             Elsevier CAS class file (single column).
cas-common.sty         Shared CAS package required by cas-sc.cls.
cas-model2-names.bst   Elsevier author-year (Harvard) BibTeX style.
thumbnails/            Small icons used by the CAS class.
figures/               Example placeholder figure.

Compile
-------
  pdflatex main
  bibtex   main
  pdflatex main
  pdflatex main
(or: latexmk -pdf main.tex)

On Overleaf: New Project > Upload Project > select this zip.

Open access
-----------
Elsevier's open access journals use the same CAS/elsarticle LaTeX templates as
subscription journals. Open access, the CC BY licence and the APC are chosen
during submission, not in the LaTeX source. Check the target journal's Guide
for Authors for the required end-of-paper statements (placeholders in main.tex).

Two-column version
------------------
For double-column format, change \documentclass{cas-sc} to cas-dc
(cas-dc.cls, not included) and use table*/figure* for wide floats.
