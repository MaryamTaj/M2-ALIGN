# Trillium GPU · multilingual baselines

Use the [GPU login](https://docs.scinet.utoronto.ca/index.php/SSH).
Check the SSH host key before first use. From the Mac checkout on this branch run

```bash
bash trillium/transfer.sh
```

Override `RORQUAL_HOST` (default `rorqual_m2`) or `TRILLIUM_HOST` (default
`santimn@trillium-gpu.scinet.utoronto.ca`) for other SSH profiles.
The script streams the 17 panels from Rorqual through a temporary local tar file.
It resolves links, copies only referenced images and rewrites image paths.
It stages the committed tree and dataset in a fresh scratch directory on Trillium.
Keep the printed cd command. No training data, Hugging Face token, virtual environment
or Rorqual Slurm jobs are transferred.

On Trillium GPU use that cd command, then run

```bash
bash trillium/setup.sh
bash trillium/submit.sh --dry-run
bash trillium/submit.sh pangea-7b aya-vision-8b
bash trillium/vfa.sh
# Run the command printed by vfa.sh to submit the VFA evaluations.
squeue -u "$USER"
```

Setup uses the Alliance torch wheelhouse and installs Transformers 5 in a
dedicated environment. It records package versions in trillium-packages.txt.
Set and export M2_MODULES before setup and submission to override module names,
or set it to an empty string for a preconfigured environment. M2_VENV and
M2_ACCOUNT override the environment and Slurm account. If only one model is
available, pass its name to both setup.sh and submit.sh. For restricted downloads
authenticate on the login node using the same HF_HOME ($SCRATCH/huggingface).
Keep credentials out of Slurm job environments.

VFA reuses a completed merge at $SCRATCH/M2-ALIGN/models/llava-ov-8b-vfa.
Otherwise it caches the two source models and the [authors' Qwen3-8B-Base
fine-tune](https://github.com/sustech-nlp/VFA) from ModelScope, then schedules
src.build_vfa. To reuse a local unmerged fine-tune set VFA_FINETUNED to its
absolute directory. This merge is separate from training M2-ALIGN.

Each submission creates a fresh results directory. Check jobs.tsv before
resubmitting. Each model gets two one-GPU smoke jobs (one item per language)
and two dependent full jobs on xgqa and cvqa_mcq. Inspect full/MODEL/BENCHMARK/summary.json.
VFA uses 65536 and 602112 visual pixels respectively. Pangea and Aya use their
native processors. All use direct scoring. No mapping jobs are submitted.

To finish a partially submitted chain, run
`bash trillium/submit.sh --resume results.XXXXXX pangea-7b` with the original
results directory. This skips jobs recorded in jobs.tsv, including failed
jobs. Check their state before resuming. Full evaluations depend on successful
smoke tests. A failed prerequisite may leave a pending job with reason
DependencyNeverSatisfied on Trillium.

## Move the three training seeds from Rorqual

The migration wrapper targets Santiago's existing scratch checkout
`/scratch/santimn/m2-trillium.qlGGBD` and the same SSH profiles as transfer.sh.
Run `bash trillium/migrate.sh` from the committed Mac checkout once.
It installs training scripts on Trillium, reads each run's jobs.tsv and Slurm
accounting on Rorqual, and submits a CPU export there. It leaves all source
jobs alone. Only successful stages are eligible for checkpoint reuse.
Jobs that finish after the accounting snapshot are excluded from that snapshot.
Check `$SCRATCH/m2-pack-JOBID.log` on Rorqual. A partial archive is unusable.

Run `bash trillium/cache_training.sh` on Trillium GPU from that checkout.
Use Globus to copy the completed m2-train.tar from Rorqual scratch to the
top of Trillium scratch. Allow room for the archive and its extracted copy.
After transfer, run `bash trillium/start_training.sh --dry-run` to extract
and inspect, then `bash trillium/start_training.sh` to submit. Run from a
normal login environment with SCRATCH pointing at cluster scratch.
The launcher reuses recorded job IDs on subsequent calls. It does not retry
failed jobs automatically. Check M2-ALIGN/runs/*/trillium.tsv and logs.

The three single-GPU Stage 3 jobs per seed each run one epoch, restoring
the latest weights, optimizer, random states, update count and best loss.
Evaluation uses the best mapping across epochs. Stage 1 uses four GPUs.
The two CVQA protocols and xGQA depend on successful training. The optional
CVQA translate-then-test job uses cached translations when panels match.

For imported Stage 1 runs whose Stage 2 failed before writing a checkpoint,
use `bash trillium/start_training.sh --retry-s2 SEED:FAILED_JOB` with one
or more pairs. Add `--dry-run` first to inspect the new chains. The launcher
checks Slurm accounting and the queue, preserves the old job ledger and
skips unrelated seeds and translation. The shared env.sh disables optional
Hub kernels before Python starts, including jobs still waiting in Slurm.
