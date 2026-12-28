"""Train the mapping for one stage.

launch.py submits one job per stage and passes every path as a flag.
The job loads the previous stage's mapping (--load-from), trains it, and
saves the checkpoint with the lowest validation loss (--save-to).

One GPU:    python -m src.train --stage 2 ...
Many GPUs:  torchrun --nproc-per-node 4 -m src.train --stage 1 ...
"""
from __future__ import annotations

import argparse
import os
import random

import torch
import torch.distributed as dist

from src.loaders import make_replay_loader, make_train_loaders
from src.model import MappedVLM

SEED = 42
LEARNING_RATE = 2e-5
EPOCHS = 3
GRAD_CLIP = 1.0
# Rows per GPU per batch, and rows per update over all GPUs. The number of
# batches per update follows from these and the GPU count.
BATCH_SIZE = {1: 2, 2: 4, 3: 4}
ROWS_PER_UPDATE = {1: 24, 2: 32, 3: 32}
REPLAY_STAGE = 3
REPLAY_EVERY = 3
LOG_EVERY = 50

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the mapping for one stage.")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--load-from", default="", help="Mapping checkpoint to start from. Empty: start fresh.")
    parser.add_argument("--save-to", required=True, help="Where to save the best mapping checkpoint (.pt).")
    parser.add_argument("--cg50", action="store_true", help="Use cultural replacement in stage 3.")
    parser.add_argument("--no-replay", action="store_true", help="Disable all stage-3 replay for the plain and CG50 comparison.")
    parser.add_argument("--translation-replay", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--one-epoch", action="store_true",
                        help="Train only the next epoch, then exit. Run once per epoch to finish the stage.")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke test: stop each epoch after this many updates.")
    args = parser.parse_args()
    if args.one_epoch and args.stage == REPLAY_STAGE and not args.no_replay:
        parser.error("--one-epoch cannot resume replay: add --no-replay")
    train(args)


def train(args) -> None:
    rank, world_size, device = init_distributed()
    set_seed(args.seed)
    model = build_model(args.backbone, args.encoder, device)
    if args.load_from:
        load_mapping(model, args.load_from)
    if world_size > 1:
        # Every GPU must start from the same mapping.
        for p in model.mapping.parameters():
            dist.broadcast(p.data, src=0)
    # Recompute activations in the backward pass to save memory. Every
    # backbone needs it in Stage 3 (replay's 512-token math targets);
    # Gemma 3 also needs it in Stage 2. See backbone.checkpoint_stages.
    if args.stage in model.backbone.checkpoint_stages:
        model.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.backbone.model.config.use_cache = False

    batch_size = BATCH_SIZE[args.stage]
    train_loader, val_loader = make_train_loaders(args.stage, model, batch_size, args.seed, rank, world_size, cg50=args.cg50)
    replay = None
    if args.stage == REPLAY_STAGE and not args.no_replay:
        replay = replay_batches(make_replay_loader(model, args.translation_replay, batch_size))
    optimizer = torch.optim.AdamW(model.mapping.parameters(), lr=LEARNING_RATE)

    progress = {"epoch": 0, "step": 0, "best_val": float("inf")}
    if args.one_epoch and os.path.exists(state_path(args.save_to)):
        progress = load_state(state_path(args.save_to), model, optimizer, rank)
    first_epoch, step, best_val = progress["epoch"], progress["step"], progress["best_val"]
    last_epoch = min(first_epoch + 1, EPOCHS) if args.one_epoch else EPOCHS
    for epoch in range(first_epoch, last_epoch):
        step = train_epoch(model, train_loader, replay, optimizer, args, rank, world_size, step)
        val_loss = validate(model, val_loader, world_size, args.max_steps)
        if rank == 0:
            print(f"epoch {epoch} | step {step} | val_loss {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(args.save_to, model, val_loss)
                print(f"saved best checkpoint -> {args.save_to}", flush=True)
        if args.one_epoch:
            progress = {"epoch": epoch + 1, "step": step, "best_val": best_val}
            save_state(state_path(args.save_to), model, optimizer, progress, rank, world_size)

    if world_size > 1:
        dist.destroy_process_group()


def init_distributed() -> tuple[int, int, torch.device]:
    """Return (rank, world_size, device). torchrun sets LOCAL_RANK; a plain python run uses one GPU."""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, torch.device("cuda")
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(backbone: str, encoder: str, device: torch.device) -> MappedVLM:
    return MappedVLM(backbone, encoder).to(device)


def load_mapping(model: MappedVLM, path: str) -> None:
    model.mapping.load_state_dict(torch.load(path, map_location="cpu")["mapping"])


def save_checkpoint(path: str, model: MappedVLM, val_loss: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"mapping": model.mapping.state_dict(), "val_loss": val_loss}, path)


def state_path(save_to: str) -> str:
    """Where --one-epoch keeps what the next epoch needs, next to the best checkpoint."""
    return os.path.join(os.path.dirname(save_to), "training_state.pt")


def save_state(path: str, model: MappedVLM, optimizer, progress: dict, rank: int, world_size: int) -> None:
    """Save the latest mapping, the optimizer, the progress and every GPU's random state."""
    random_states = [(torch.get_rng_state(), torch.cuda.get_rng_state())]
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, random_states[0])
        random_states = gathered
    if rank != 0:
        return
    state = {
        "mapping": model.mapping.state_dict(), "optimizer": optimizer.state_dict(),
        "progress": progress, "random_states": random_states,
    }
    # Write to a temporary file first, so a job that stops here never leaves a broken state.
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_state(path: str, model: MappedVLM, optimizer, rank: int) -> dict:
    """Restore what save_state saved. Returns the progress. The next epoch then runs as if training never stopped."""
    state = torch.load(path, map_location="cpu")
    model.mapping.load_state_dict(state["mapping"])
    optimizer.load_state_dict(state["optimizer"])
    cpu_state, gpu_state = state["random_states"][rank]
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(gpu_state)
    return state["progress"]


def replay_batches(loader):
    """Replay batches without end. The loader reshuffles on every pass."""
    while True:
        yield from loader


def batches_per_update(stage: int, world_size: int) -> int:
    """How many batches each GPU adds up before one update, so that every GPU count trains the same way."""
    rows_per_step = BATCH_SIZE[stage] * world_size
    if ROWS_PER_UPDATE[stage] % rows_per_step:
        raise ValueError(f"stage {stage}: {world_size} GPUs cannot split {ROWS_PER_UPDATE[stage]} rows per update evenly")
    return ROWS_PER_UPDATE[stage] // rows_per_step


def train_epoch(model, loader, replay, optimizer, args, rank, world_size, step) -> int:
    """One pass over the training rows. Returns the update count so far. Only rank 0 prints."""
    model.train()
    accum = batches_per_update(args.stage, world_size)
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        loss = model(batch)
        (loss / accum).backward()
        logs = {"train/loss": loss.item()}
        if replay is not None and i % REPLAY_EVERY == 0:
            replay_loss = model(next(replay))
            (replay_loss / accum).backward()
            logs["train/replay_loss"] = replay_loss.item()

        if (i + 1) % accum == 0:
            update(model, optimizer, world_size)
            step += 1
            if rank == 0 and step % LOG_EVERY == 0:
                print(f"step {step} | " + " | ".join(f"{k} {v:.4f}" for k, v in logs.items()), flush=True)
            if args.max_steps and step % args.max_steps == 0:
                break
    return step


def update(model, optimizer, world_size: int) -> None:
    """Average the mapping's gradients across GPUs, clip them, and take one optimizer step."""
    params = list(model.mapping.parameters())
    if world_size > 1:
        for p in params:
            dist.all_reduce(p.grad)
            p.grad /= world_size
    torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def validate(model, loader, world_size: int, max_steps: int) -> float:
    """Mean loss over the validation rows. Each GPU scores its own slice, then the totals are combined."""
    model.eval()
    totals = torch.zeros(2, device=model.backbone.device)  # [sum of batch losses, number of batches]
    for i, batch in enumerate(loader):
        totals += torch.stack([model(batch).float(), torch.ones((), device=totals.device)])
        if max_steps and i + 1 >= max_steps:
            break
    if world_size > 1:
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()

if __name__ == "__main__":
    main()
