#!/usr/bin/env bash
# Download the CMU keystroke-dynamics benchmark into data/
set -e
mkdir -p data
curl -fsSL -o data/DSL-StrongPasswordData.csv "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
echo "done: $(wc -l < data/DSL-StrongPasswordData.csv) lines"
