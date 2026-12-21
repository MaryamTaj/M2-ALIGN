# Activate the environment:
module --force purge
module load StdEnv/2023
module load python/3.11.5
module load cudacore/.12.2.2
module load arrow/18.1.0
source $SCRATCH/venvs/m2-align/bin/activate

# (ON WORKSTATION ONLY)####################################################
python -m venv .venv && source .venv/bin/activate
pip install datasets requests pillow
pip install "datasets<4.0"
tmux new -s M2ALIGN

tmux new-window -t M2ALIGN -n bn
tmux attach -t M2ALIGN:bn
source .venv/bin/activate
python Stage1/load_text.py --languages Bengali --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n ru
tmux attach -t M2ALIGN:ru
source .venv/bin/activate
python Stage1/load_text.py --languages Russian --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n de
tmux attach -t M2ALIGN:de
source .venv/bin/activate
python Stage1/load_text.py --languages German --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n zh
tmux attach -t M2ALIGN:zh
source .venv/bin/activate
python Stage1/load_text.py --languages Chinese --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n pt
tmux attach -t M2ALIGN:pt
source .venv/bin/activate
python Stage1/load_text.py --languages Portuguese --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n id
tmux attach -t M2ALIGN:id
source .venv/bin/activate
python Stage1/load_text.py --languages Indonesian --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n ko
tmux attach -t M2ALIGN:ko
source .venv/bin/activate
python Stage1/load_text.py --languages Korean     --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n jv
tmux attach -t M2ALIGN:jv
source .venv/bin/activate
python Stage1/load_text.py --languages Javanese   --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n mn
tmux attach -t M2ALIGN:mn
source .venv/bin/activate
python Stage1/load_text.py --languages Mongolian  --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n si
tmux attach -t M2ALIGN:si
source .venv/bin/activate
python Stage1/load_text.py --languages Sinhalese  --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n ga
tmux attach -t M2ALIGN:ga
source .venv/bin/activate
python Stage1/load_text.py --languages Irish      --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

// Big-headroom, low-resource CVQA-only languages (no xGQA coverage).
// Oromo is a low-mined NLLB pair -- check the log's "wrote N pairs" line;
// it may fall short of 100000.
tmux new-window -t M2ALIGN -n am
tmux attach -t M2ALIGN:am
source .venv/bin/activate
python Stage1/load_text.py --languages Amharic    --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n ig
tmux attach -t M2ALIGN:ig
source .venv/bin/activate
python Stage1/load_text.py --languages Igbo       --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

tmux new-window -t M2ALIGN -n om
tmux attach -t M2ALIGN:om
source .venv/bin/activate
python Stage1/load_text.py --languages Oromo      --output_dir $SCRATCH/M2-ALIGN/Stage1/data --n_samples 100000

// Transfer to /scratch/tajm/M2-ALIGN/Stage1/data/ using Globus.
###########################################################################
LANG=bn sbatch --job-name=stage1_train_bn Stage1/job-scripts/train.sh
LANG=ru sbatch --job-name=stage1_train_ru Stage1/job-scripts/train.sh
LANG=de sbatch --job-name=stage1_train_de Stage1/job-scripts/train.sh
LANG=zh sbatch --job-name=stage1_train_zh Stage1/job-scripts/train.sh
LANG=pt sbatch --job-name=stage1_train_pt Stage1/job-scripts/train.sh
LANG=id sbatch --job-name=stage1_train_id Stage1/job-scripts/train.sh
LANG=ko sbatch --job-name=stage1_train_ko Stage1/job-scripts/train.sh
LANG=jv sbatch --job-name=stage1_train_jv Stage1/job-scripts/train.sh
LANG=mn sbatch --job-name=stage1_train_mn Stage1/job-scripts/train.sh
LANG=si sbatch --job-name=stage1_train_si Stage1/job-scripts/train.sh
LANG=ga sbatch --job-name=stage1_train_ga Stage1/job-scripts/train.sh
LANG=am sbatch --job-name=stage1_train_am Stage1/job-scripts/train.sh
LANG=ig sbatch --job-name=stage1_train_ig Stage1/job-scripts/train.sh
LANG=om sbatch --job-name=stage1_train_om Stage1/job-scripts/train.sh

# (ON WORKSTATION ONLY)####################################################
tmux new-window -t M2ALIGN -n Stage2
source .venv/bin/activate
python Stage2/load_base_data.py --stats-only --languages pt,id,ko,jv,mn,si,ga,ru,de,zh,bn,am,ig,om --max-rows 2000000

// am/ig/om: native WIT coverage will likely be near-zero (tiny Igbo/Oromo
// Wikipedias) -- the --stats-only run above tells you the real cap per
// language; the translated-CC3M slice below carries the actual load.
python Stage2/load_base_data.py --languages bn,ru,de,zh,pt,id,ko,jv,mn,si,ga,am,ig,om --n-per-language 1236 --cc3m-samples 50000 --output-dir $SCRATCH/M2-ALIGN/Stage2/data

// Transfer to /scratch/tajm/M2-ALIGN/Stage2/data/ using Globus.
###########################################################################
LANG=bn sbatch --job-name=stage2_load_translated_data_bn Stage2/job-scripts/load_translated_data.sh
LANG=ru sbatch --job-name=stage2_load_translated_data_ru Stage2/job-scripts/load_translated_data.sh
LANG=de sbatch --job-name=stage2_load_translated_data_de Stage2/job-scripts/load_translated_data.sh
LANG=zh sbatch --job-name=stage2_load_translated_data_zh Stage2/job-scripts/load_translated_data.sh
LANG=pt sbatch --job-name=stage2_load_translated_data_pt Stage2/job-scripts/load_translated_data.sh
LANG=id sbatch --job-name=stage2_load_translated_data_id Stage2/job-scripts/load_translated_data.sh
LANG=ko sbatch --job-name=stage2_load_translated_data_ko Stage2/job-scripts/load_translated_data.sh
LANG=jv sbatch --job-name=stage2_load_translated_data_jv Stage2/job-scripts/load_translated_data.sh
LANG=mn sbatch --job-name=stage2_load_translated_data_mn Stage2/job-scripts/load_translated_data.sh
LANG=si sbatch --job-name=stage2_load_translated_data_si Stage2/job-scripts/load_translated_data.sh
LANG=ga sbatch --job-name=stage2_load_translated_data_ga Stage2/job-scripts/load_translated_data.sh
LANG=am sbatch --job-name=stage2_load_translated_data_am Stage2/job-scripts/load_translated_data.sh
LANG=ig sbatch --job-name=stage2_load_translated_data_ig Stage2/job-scripts/load_translated_data.sh
LANG=om sbatch --job-name=stage2_load_translated_data_om Stage2/job-scripts/load_translated_data.sh

LANG=bn sbatch --job-name=stage2_train_bn Stage2/job-scripts/train.sh
LANG=ru sbatch --job-name=stage2_train_ru Stage2/job-scripts/train.sh
LANG=de sbatch --job-name=stage2_train_de Stage2/job-scripts/train.sh
LANG=zh sbatch --job-name=stage2_train_zh Stage2/job-scripts/train.sh
LANG=pt sbatch --job-name=stage2_train_pt Stage2/job-scripts/train.sh
LANG=id sbatch --job-name=stage2_train_id Stage2/job-scripts/train.sh
LANG=ko sbatch --job-name=stage2_train_ko Stage2/job-scripts/train.sh
LANG=jv sbatch --job-name=stage2_train_jv Stage2/job-scripts/train.sh
LANG=mn sbatch --job-name=stage2_train_mn Stage2/job-scripts/train.sh
LANG=si sbatch --job-name=stage2_train_si Stage2/job-scripts/train.sh
LANG=ga sbatch --job-name=stage2_train_ga Stage2/job-scripts/train.sh
LANG=am sbatch --job-name=stage2_train_am Stage2/job-scripts/train.sh
LANG=ig sbatch --job-name=stage2_train_ig Stage2/job-scripts/train.sh
LANG=om sbatch --job-name=stage2_train_om Stage2/job-scripts/train.sh

# (ON WORKSTATION ONLY)####################################################
// Stage 3 train QA
python Stage3/load_base_data.py --n_samples 30000 --seed 42 \
  --output Stage3/data/en.jsonl
###########################################################################
LANG=bn sbatch --job-name=stage3b_load_vqa_bn Stage3/job-scripts/load_translated_data.sh
LANG=ru sbatch --job-name=stage3b_load_vqa_ru Stage3/job-scripts/load_translated_data.sh
LANG=de sbatch --job-name=stage3b_load_vqa_de Stage3/job-scripts/load_translated_data.sh
LANG=zh sbatch --job-name=stage3b_load_vqa_zh Stage3/job-scripts/load_translated_data.sh
LANG=pt sbatch --job-name=stage3b_load_vqa_pt Stage3/job-scripts/load_translated_data.sh
LANG=id sbatch --job-name=stage3b_load_vqa_id Stage3/job-scripts/load_translated_data.sh
LANG=ko sbatch --job-name=stage3b_load_vqa_ko Stage3/job-scripts/load_translated_data.sh
LANG=jv sbatch --job-name=stage3b_load_vqa_jv Stage3/job-scripts/load_translated_data.sh
LANG=mn sbatch --job-name=stage3b_load_vqa_mn Stage3/job-scripts/load_translated_data.sh
LANG=si sbatch --job-name=stage3b_load_vqa_si Stage3/job-scripts/load_translated_data.sh
LANG=ga sbatch --job-name=stage3b_load_vqa_ga Stage3/job-scripts/load_translated_data.sh
LANG=am sbatch --job-name=stage3b_load_vqa_am Stage3/job-scripts/load_translated_data.sh
LANG=ig sbatch --job-name=stage3b_load_vqa_ig Stage3/job-scripts/load_translated_data.sh
LANG=om sbatch --job-name=stage3b_load_vqa_om Stage3/job-scripts/load_translated_data.sh

# (ON WORKSTATION ONLY)####################################################
// Stage 3 test QA
python Stage3/load_evaluation_data.py --benchmark xgqa --languages bn,de,ru,zh,pt,id,ko \
  --output_dir Stage3/data
python Stage3/load_evaluation_data.py --benchmark cvqa --languages bn,ru,zh,pt,id,ko,jv,mn,si,ga,am,ig,om \
  --output_dir Stage3/data
python Stage3/load_evaluation_data.py --benchmark worldcuisines_task1 --languages bn,ru,zh,id,ko,jv,si
python Stage3/load_evaluation_data.py --benchmark worldcuisines_task2 --languages bn,ru,zh,id,ko,jv,si

// Stage 3 images
wget -c https://nlp.stanford.edu/data/gqa/images.zip
// GQA's train images
jq -r '.vg_image_id' Stage3/data/en.jsonl \
  | sort -u > /tmp/needed_train_ids.txt
// GQA's test images
jq -r '.vg_image_id' Stage3/data/xgqa/{bn,de,ru,zh,pt,id,ko}.jsonl \
  | sort -u > /tmp/needed_xgqa_ids.txt
// Take the union (need images for both training and xGQA eval)
sort -u /tmp/needed_train_ids.txt /tmp/needed_xgqa_ids.txt > /tmp/needed_all.txt

python3 -c "
import zipfile
needed = {line.strip() for line in open('/tmp/needed_all.txt')}
with zipfile.ZipFile('images.zip') as z:
    names = set(z.namelist())
    members = [f'images/{i}.jpg' for i in needed if f'images/{i}.jpg' in names]
    z.extractall('Stage3/data/gqa', members=members)
    print(f'extracted {len(members)} of {len(needed)} needed images')
"
ls Stage3/data/gqa/images | sed 's/\.jpg$//' | sort -u > /tmp/have_ids.txt
comm -23 /tmp/needed_all.txt /tmp/have_ids.txt | wc -l   # must print 0

rm images.zip

// Transfer to /scratch/tajm/M2-ALIGN/Stage3/data/ using Globus.
###########################################################################
LANG=bn sbatch --job-name=stage3b_train_vqa_bn Stage3/job-scripts/train.sh
LANG=ru sbatch --job-name=stage3b_train_vqa_ru Stage3/job-scripts/train.sh
LANG=de sbatch --job-name=stage3b_train_vqa_de Stage3/job-scripts/train.sh
LANG=zh sbatch --job-name=stage3b_train_vqa_zh Stage3/job-scripts/train.sh
LANG=pt sbatch --job-name=stage3b_train_vqa_pt Stage3/job-scripts/train.sh
LANG=id sbatch --job-name=stage3b_train_vqa_id Stage3/job-scripts/train.sh
LANG=ko sbatch --job-name=stage3b_train_vqa_ko Stage3/job-scripts/train.sh
LANG=jv sbatch --job-name=stage3b_train_vqa_jv Stage3/job-scripts/train.sh
LANG=mn sbatch --job-name=stage3b_train_vqa_mn Stage3/job-scripts/train.sh
LANG=si sbatch --job-name=stage3b_train_vqa_si Stage3/job-scripts/train.sh
LANG=ga sbatch --job-name=stage3b_train_vqa_ga Stage3/job-scripts/train.sh
LANG=am sbatch --job-name=stage3b_train_vqa_am Stage3/job-scripts/train.sh
LANG=ig sbatch --job-name=stage3b_train_vqa_ig Stage3/job-scripts/train.sh
LANG=om sbatch --job-name=stage3b_train_vqa_om Stage3/job-scripts/train.sh

###########################################################################
LANG=ru BENCHMARK=xgqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=de BENCHMARK=xgqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=zh BENCHMARK=xgqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=pt BENCHMARK=xgqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=id BENCHMARK=xgqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=ko BENCHMARK=xgqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh


LANG=pt BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=id BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=ko BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=jv BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=mn BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=si BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=ga BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=bn BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=ru BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=zh BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=am BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=ig BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
LANG=om BENCHMARK=cvqa CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh

BENCHMARK=worldcuisines_task1 LANG=bn CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task1 LANG=ru CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task1 LANG=zh CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task1 LANG=id CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task1 LANG=ko CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task1 LANG=jv CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task1 LANG=si CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh

BENCHMARK=worldcuisines_task2 LANG=bn CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task2 LANG=ru CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task2 LANG=zh CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task2 LANG=id CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task2 LANG=ko CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task2 LANG=jv CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh
BENCHMARK=worldcuisines_task2 LANG=si CHECKPOINT_STAGE=stage3b sbatch Stage3/job-scripts/evaluate.sh

sbatch --export=BENCHMARK=xgqa,LANG=bn Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=xgqa,LANG=ru Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=xgqa,LANG=de Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=xgqa,LANG=zh Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=xgqa,LANG=pt Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=xgqa,LANG=id Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=xgqa,LANG=ko Baseline/job-scripts/evaluate.sh

sbatch --export=BENCHMARK=cvqa,LANG=pt Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=id Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=ko Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=jv Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=mn Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=si Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=ga Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=bn Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=ru Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=zh Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=am Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=ig Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=cvqa,LANG=om Baseline/job-scripts/evaluate.sh

sbatch --export=BENCHMARK=worldcuisines_task1,LANG=bn Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task1,LANG=ru Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task1,LANG=zh Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task1,LANG=id Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task1,LANG=ko Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task1,LANG=jv Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task1,LANG=si Baseline/job-scripts/evaluate.sh

sbatch --export=BENCHMARK=worldcuisines_task2,LANG=bn Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task2,LANG=ru Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task2,LANG=zh Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task2,LANG=id Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task2,LANG=ko Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task2,LANG=jv Baseline/job-scripts/evaluate.sh
sbatch --export=BENCHMARK=worldcuisines_task2,LANG=si Baseline/job-scripts/evaluate.sh


## Cultural supervision in stage 3

After building the ordinary stage-3 files, run the builder on a node with Hugging Face access.

```bash
python -m data.build_culturalground
```

For each of bn, zh, id, pt, ru and ko this writes 15,000 CulturalGround rows with English answers and 15,000 translated GQA rows under `data/stage3_cg50` in the scratch dataset. The trainer reads the regular stage-3 files for the other languages. To preview the cultural run:

```bash
python -m src.launch submit --approach mapping --backbone qwen-8b --encoder nllb-600m \
  --stages 1,2,3 --benchmarks xgqa --cg50 --no-replay --dry-run
```

Omit `--cg50` for the plain control. Use the same replay setting in both arms. For seeds that share a stage-2 checkpoint, pass that checkpoint to `src.train --stage 3 --load-from` for every seed and use a distinct `--save-to` for each. Historical panels used `VISUAL_PIXELS=65536` for xGQA and `602112` for CVQA. Set the appropriate value per evaluation and verify identical panel IDs before comparing trainer versions.

For paired accuracy use `analysis/arch_compare.py` with `--arm 'ctrl=/path/to/control/{L}.jsonl'`, an analogous cultural arm and `--full-only` for each. For xGQA supply `--image-map` pointing to one complete language result file. For the CVQA overlap audit, pass all six mixed files to `analysis/cg_entity_overlap.py` with repeated `--training` flags and each scored panel via `--panel LANG=PATH`. Its `--emit-labels` output feeds the paired analysis via `--subset-labels`. Use `analysis/cg_seed_spread.py` to summarize the paired seed reports.

## CVQA likelihood check with saved Qwen3-VL-8B and mT5-XL checkpoints

Use the same completed checkpoints and ten CVQA panels as the existing MCQ table.
From the checkout on the login node, preview the paths, then submit four evaluation jobs.

```bash
python -m src.cvqa_likelihood --dry-run
python -m src.cvqa_likelihood
# After all jobs finish, use the printed Results directory.
python -m src.cvqa_likelihood --collect /path/to/cvqa-likelihood-XXXXXX
```

Defaults are seed 42, direct Qwen, full CG50 without replay, the full run's
stage 2, and translated-only stage 3 without replay. If the MCQ row without
stage 3 used a separate run, pass `--no-stage3 /path/to/stage2/mapping.pt`.
Use `--full`, `--control` and `--seed` to match other paths or seeds.
Add `--all-ablations` to include the runs without stage 1 and without stage 2.
Each submission creates a fresh directory under `$SCRATCH/M2-ALIGN`.

This runs only `cvqa` at 602112 pixels. It hides the options and ranks answer
strings by mean token log probability. Compare the reported full minus direct
gap with the same gap in the existing `cvqa_mcq` table, per language and as
an unweighted language mean. A change in the gap measures sensitivity to
both option visibility and scoring. For paired tests across protocols, verify
the original MCQ item records against these outputs first.
