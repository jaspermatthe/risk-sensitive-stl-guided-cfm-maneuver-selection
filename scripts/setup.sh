#!/usr/bin/env bash
set -euo pipefail
# Activate a Python 3.10 environment before running this script.
python -m pip install wheel setuptools 'Cython==0.29.37' 'cmake==3.31.10'
if [[ "$(uname -s)" == Linux ]]; then
    python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation 'pyrvo2 @ git+https://github.com/sybrenstuvel/Python-RVO2.git@c2c46ba8d59556aa10faf03479293236efea154d'
