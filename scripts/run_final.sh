#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python3 -m dtcalib run --set test > results/run_test_L1.log 2>&1
python3 -m dtcalib run --set test --latency 3 --strategies B_sumo_calibrator C_proposed > results/run_test_L3.log 2>&1
python3 -m dtcalib report > results/report.log 2>&1
echo done > results/ALL_DONE
