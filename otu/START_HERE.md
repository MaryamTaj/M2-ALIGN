# M2-ALIGN on the Ontario Tech cluster

Thank you for running this. You need to submit one experiment three times with different random seeds, check on it now and then, and send one file back.

**What it does.** It trains a small layer that connects a multilingual text encoder (mT5-XL) to a vision-language model (Gemma 3 12B). Training has two stages, called stage 2 and stage 3 (there was once a stage 1, which we dropped). The result is then tested on two visual question answering benchmarks, xGQA and CVQA.

**What it needs**

| | |
|---|---|
| Your time | A few setup steps, then short check-ins |
| GPUs | Training uses one full H200 at a time. Each of the three tests uses one 71 GB H200 slice. |
| Disk | About 90 GB |
| Accounts | A free Hugging Face account |

Run every command on the login node, in the order shown.

## 1. Check the files

You should have these files in one folder:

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

The default location is `~/m2align`. If your home folder is too small, use another folder that compute nodes can read, and use it in place of `$HOME/m2align` below.

```bash
export SCRATCH="$HOME/m2align"
mkdir -p "$SCRATCH/M2-ALIGN"
tar -xzf code.tar.gz -C "$SCRATCH"
for f in data_rows images_stage2 images_stage3_eval; do
  tar -xf "$f.tar" -C "$SCRATCH/M2-ALIGN"
done
cd "$SCRATCH/code"
```

If you chose another folder, also change the `SCRATCH` line in `otu/env.sh`. Then load the settings:

```bash
source otu/env.sh
```

**Each time you open a new terminal**, go back to the `code` folder and run `source otu/env.sh` again.

## 3. Install the Python packages

This uses [uv](https://docs.astral.sh/uv/), which also installs Python 3.11 for you.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11 "$M2_VENV"
source "$M2_VENV/bin/activate"
uv pip install -r otu/requirements.txt
```

## 4. Download the models

1. Sign in to Hugging Face and accept the licence at <https://huggingface.co/google/gemma-3-12b-it>.
2. Create a **read** token at <https://huggingface.co/settings/tokens>.
3. Run these commands. Paste your token when asked.

```bash
hf auth login
python otu/download_models.py
```

## 5. Check the setup

```bash
python otu/check_setup.py
sinfo -o "%P %G %l"
```

The first command should print `ALL GOOD`. If not, it lists what is missing.

The second lists the cluster's GPU names and time limits. Look for `h200_nvl` and `h200_nvl_3g.71gb`, and a limit of 7 days. If the names differ, change `WHOLE_GPU` and `GPU_SLICE` near the top of `src/launch.py`, and the `--gres` value in step 6.

## 6. Run a short test

Please do not skip this. It tries both stages for a few steps, so problems show up now and not days later.

```bash
sbatch --job-name=m2_smoke --gres=gpu:h200_nvl:1 --time=2:00:00 \
  --output="$SCRATCH/smoke_%j.log" job.sh bash otu/smoke_test.sh
```

When the job ends, run:

```bash
grep "SMOKE TEST PASSED" "$SCRATCH"/smoke_*.log
```

It should print a line with `SMOKE TEST PASSED`. The accuracy in the log means nothing, because the model has barely trained. If nothing is printed, the test failed. Debug it before you go on to step 7.

## 7. Submit the experiment

We run the same experiment with three random seeds (42, 13 and 7) and average the scores. This shows whether a result is real or luck.

Look at the jobs for one seed first. This submits nothing:

```bash
bash otu/submit.sh --dry-run
```

Then submit all three seeds:

```bash
bash otu/submit.sh --seed 42
bash otu/submit.sh --seed 13
bash otu/submit.sh --seed 7
```

This submits 27 jobs. Each seed has 6 training jobs and 3 test jobs, and its own results folder. The seeds run at the same time if enough GPUs are free. Within a seed, each job waits for the one it depends on, so most jobs will show `Dependency` in the queue. That is normal.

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

The first command should list nine files: `xgqa`, `cvqa` and `cvqa_english` for each of the three seeds. The second creates `m2align_results.tar.gz` in your `SCRATCH` folder. Send that file to Maryam.

Please keep the `m2align` folder until Maryam confirms that the results arrived.

## Optional: one extra test

If you have a GPU slice to spare, this fills in one missing baseline. It needs no training and can run at any time after step 6. The questions are already translated:

```bash
python3 -m src.launch submit --approach translate-then-test --backbone gemma-12b --benchmarks xgqa
```

Step 9 packs its result too, so a tenth `summary.json` will be listed.
