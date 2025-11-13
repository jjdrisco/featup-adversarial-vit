#!/bin/bash
# Compile NeurIPS paper

echo "Compiling NeurIPS paper..."

# Run pdflatex twice for references
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# Clean up auxiliary files
rm -f main.aux main.log main.out main.bbl main.blg

echo "Done! Paper compiled to main.pdf"
