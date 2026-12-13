#!/bin/sh
set -eu
cd "$(dirname "$0")"
stage=$(mktemp -d .build.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
python3 prepare_data.py "$stage"
g++ -std=c++17 -O3 -march=native -fopenmp -ffp-contract=fast -fno-math-errno main.cpp -o "$stage/rill"
mv -f "$stage/context.dat" "$stage/encoder.dat" .
mv -f "$stage/rill" .
