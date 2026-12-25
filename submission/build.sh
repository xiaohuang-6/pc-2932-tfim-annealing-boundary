#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/opt/intel/oneapi/mkl/2025.3
libs=$root/lib/intel64
g++ -O3 -std=c++17 -march=x86-64-v3 -Wall -Wextra -Wpedantic -Werror -fopenmp -fno-math-errno \
    -I"$root/include" solve_v2.cpp -L"$libs" -Wl,-rpath,"$libs",--no-as-needed \
    -lmkl_gf_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl -o solve_v2
