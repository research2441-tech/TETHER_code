#!/bin/bash
# Fetches the public inputs into ./data and checks them against SHA256SUMS.txt
set -e
cd "$(dirname "$0")"; mkdir -p data; cd data
echo "BurstGPT: download BurstGPT_1.csv from the releases page of https://github.com/HPMLL/BurstGPT into ./data"
curl -L -o azure2023_code.csv https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv
curl -L -o azure2023_conv.csv https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv
[ -d lwa ] || git clone --depth 1 https://github.com/dos-group/lets-wait-awhile.git lwa
if [ ! -d topohub ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/piotrjurkiewicz/topohub.git topohub
  (cd topohub && git sparse-checkout set data/sndlib)
fi
cd ..; sha256sum -c SHA256SUMS.txt --ignore-missing
