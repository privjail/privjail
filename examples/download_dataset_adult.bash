#!/bin/bash
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$script_dir/data"
cd "$script_dir/data"

curl -L -o adult.zip https://www.kaggle.com/api/v1/datasets/download/wenruliu/adult-income-dataset
unzip adult.zip

test_samples=16281
train_samples=32561
head -n $(( test_samples + 1 )) adult.csv > adult_test.csv
head -n 1 adult.csv > adult_train.csv
tail -n $(( train_samples )) adult.csv >> adult_train.csv
