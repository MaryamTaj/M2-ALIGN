# M2-ALIGN on the Ontario Tech cluster

This trains a small layer that connects a multilingual text encoder (mT5-XL) to a vision-language model. Training has two stages, called stage 2 and stage 3 (there was once a stage 1, which we dropped). Each model is then tested on two visual question answering benchmarks, xGQA and CVQA.

There are three vision-language models: **Gemma 3 12B**, **Qwen3-VL-8B** and **LLaVA-OneVision-1.5-8B**. Each one is trained with three random seeds.

**What it needs**

| | |
|---|---|
| GPUs | One 71 GB H200 slice per job. Training can also use a whole H200 (see step 7). |
| Disk | About 130 GB in your lab's `/project` folder. The home folder is too small. |
| Accounts | A free Hugging Face account |

Run every command on the login node, in the order shown.

## 1. Check the files

Put these files in `/project/<lab>/<username>/m2align/package`:

| File | Size | Contents |
|---|---|---|
| `code.tar.gz` | under 1 MB | Code and helper scripts |
| `data_rows.tar` | 0.2 GB | Training and test questions |
| `images_stage2.tar` | 8.4 GB | Images for stage 2 |
| `images_stage3_eval.tar` | 7.5 GB | Images for stage 3 and the tests |
| `SHA256SUMS` | tiny | Checks that the copies are intact |

Go to that folder and run:

```bash
sha256sum -c SHA256SUMS
```

Every line should end in `OK`. If one does not, copy that file again.

## 2. Unpack

From the same folder:

```bash
mkdir -p ../M2-ALIGN
tar -xzf code.tar.gz -C ..
for f in data_rows images_stage2 images_stage3_eval; do
  tar -xf "$f.tar" -C ../M2-ALIGN
done
cd ../code
source otu/env.sh
```

**Each time you open a new terminal**, go back to the `code` folder and run `source otu/env.sh` again.

## 3. Install the Python packages

```bash
uv venv --python 3.11 "$M2_VENV"
source "$M2_VENV/bin/activate"
uv pip install -r otu/requirements.txt
```

## 4. Download the models

1. Sign in to Hugging Face and accept the licence at <https://huggingface.co/google/gemma-3-12b-it>.
2. Create a **read** token at <https://huggingface.co/settings/tokens>.
3. Run this line on its own, then paste the token. Nothing appears as you paste.

```bash
read -rsp "Paste token: " HF_TOKEN; export HF_TOKEN; echo
```

Then download the models:

```bash
python otu/download_models.py        # Gemma and the mT5-XL encoder
bash otu-extra.sh download           # Qwen and LLaVA
unset HF_TOKEN
```

## 5. Check the setup

```bash
python otu/check_setup.py
sinfo -N -o "%N %G"
```

The first command should print `ALL GOOD`. If not, it lists what is missing. The second should list `h200_nvl` and `h200_nvl_3g.71gb`.

## 6. Run the short tests

Please do not skip this. It tries both stages for a few steps, so problems show up now and not days later.

```bash
sbatch --job-name=smoke-gemma-12b --gres="gpu:$M2_TRAIN_GPU:1" --time=2:00:00 \
  --output="$SCRATCH/smoke_gemma-12b_%j.log" job.sh bash otu/smoke_test.sh
bash otu-extra.sh smoke
```

When the three jobs end, run:

```bash
grep "^SMOKE TEST PASSED" "$SCRATCH"/smoke_*.log
```

It should print three lines, one per model. The accuracy in the logs means nothing, because the models have barely trained. If a model is missing, its test failed. Debug it before you submit that model.

## 7. Submit the experiments

Look at the jobs for one seed first. This submits nothing:

```bash
bash otu/submit.sh --dry-run
```

Then submit Gemma with its three seeds:

```bash
bash otu/submit.sh --seed 42
bash otu/submit.sh --seed 13
bash otu/submit.sh --seed 7
```

And the other two models, each with the same three seeds:

```bash
bash otu-extra.sh submit qwen-8b
bash otu-extra.sh submit llava-ov-8b
```

Each model has 27 jobs: 6 training jobs and 3 test jobs for each seed. Each seed has its own results folder. Within a seed, each job waits for the one it depends on, so most jobs will show `Dependency` in the queue. That is normal.

**To train on a whole H200 instead of a slice**, put `M2_TRAIN_GPU=h200_nvl` in front of a submit command, for example `M2_TRAIN_GPU=h200_nvl bash otu/submit.sh --seed 42`. It is faster, but there are few whole cards, so it may wait longer.

## 8. Check on it

```bash
squeue --me
tail -n 5 "$SCRATCH"/M2-ALIGN/runs/*/logs/*.log
```

- **Healthy training** prints a loss every 50 updates, and `saved best checkpoint` after an epoch that improves the model.
- **If the cluster restarts a job**, leave it alone. It repeats only the current epoch.
- **If a job fails**, the later jobs for that seed are cancelled. The other seeds carry on. Debug the failed job, starting with its log. Please do not resubmit with `--overwrite`, because that deletes the saved progress.

## 9. Send the results back

When `squeue --me` shows no more M2-ALIGN jobs, run:

```bash
ls "$SCRATCH"/M2-ALIGN/runs/*/results/*/summary.json
bash otu/pack_results.sh
```

For each model, the first command should list nine files: `xgqa`, `cvqa` and `cvqa_english` for each of the three seeds. The second creates `m2align_results.tar.gz` in your `SCRATCH` folder. Send that file to Maryam.

Please keep the `m2align` folder until Maryam confirms that the results arrived.

## Optional: one extra test

If you have a GPU slice to spare, this fills in one missing baseline. It needs no training and can run at any time after step 6. The questions are already translated:

```bash
python3 -m src.launch submit --approach translate-then-test --backbone gemma-12b --benchmarks xgqa
```

Step 9 packs its result too, so one more `summary.json` will be listed.
