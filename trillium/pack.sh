#!/bin/bash
#SBATCH --account=def-annielee
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
set -eo pipefail
module load StdEnv/2023 python/3.11.5
python -m trillium.pack_training "$1"
