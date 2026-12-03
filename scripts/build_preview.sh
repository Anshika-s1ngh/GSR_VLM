#!/bin/sh
# Compile a PREVIEW pdf locally using the stand-in class (official IEEEtran is built into Overleaf).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; T=$(mktemp -d)
cp -r "$ROOT"/paper/* "$T"/; cp "$ROOT"/preview_shim/IEEEtran.cls "$T"/
cd "$T"; pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex | tail -3 || true
cp main.pdf "$ROOT"/paper/main_preview.pdf && grep -c "Overfull\|Undefined" main.log || true
echo "preview -> paper/main_preview.pdf"
