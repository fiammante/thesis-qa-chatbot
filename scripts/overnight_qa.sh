#!/usr/bin/env bash
# Overnight QA generation, resumable: re-run the same command after any interruption.
# Order: thesis at 100 %, then FRACTION of the passages of the other documents.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
FRACTION=${FRACTION:-1.0}

# free VRAM: anything other than the QA model holds GPU memory
for m in $(ollama ps | awk 'NR>1 {print $1}'); do
  [[ "$m" == "${QA_MODEL:-qwen3:4b}" ]] || ollama stop "$m"
done

mkdir -p logs
log="logs/qa_$(date +%Y%m%d_%H%M).log"
python -m thesisqa qa-gen --fraction "$FRACTION" 2>&1 | tee "$log"
python -m thesisqa status | tee -a "$log"
