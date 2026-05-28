#!/usr/bin/env bash
set -euo pipefail

python -m src.morse_coresets.cli --suite poster --out outputs/poster_suite
python -m src.morse_coresets.cli --suite compression --out outputs/compression_sweep
