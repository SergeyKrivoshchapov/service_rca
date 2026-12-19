#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m unittest rca_bench.test_bench rca_bench.test_suite rca_features.test_features
cd rca_6h
python -m unittest test_fast test_transport test_memory
