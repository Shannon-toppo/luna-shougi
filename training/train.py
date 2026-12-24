"""Train a HalfKP network, stoppably.

    python -m training.train --data data/gen1.bin --run runs/net1 --steps 3125

Stopping and starting again:

    python -m training.control runs/net1 stop     # or just Ctrl+C
    python -m training.train --run runs/net1 --resume

--resume takes every argument from the checkpoint, so the second command needs
nothing but the run directory. Anything given on the command line alongside
--resume overrides what was saved, which is how a learning rate or a step
budget gets changed halfway through a run.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, control, dataset, holdout as holdout_module, model as model_module, quantize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="training.train", description=__doc__)
    parser.add_argument("--run", required=True, help="run directory: checkpoints, logs, control")
    parser.add_argument("--data", nargs="+", help="one or more .bin files from luna-datagen")
    parser.add_argument("--resume", action="store_true", help="carry on from the checkpoint")

    parser.add_argument("--steps", type=int, default=3125,
                        help="total optimizer steps. 3,125 is the peak measured on gen10's "
                             "data (3,125 and 6,250 tie, 1,562 and 12,500 lose, 100k loses "
                             "badly; docs/nnue-step-budget.md). Re-measure it when the data "
                             "or the recipe changes")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-schedule", choices=("step", "cosine"), default="step",
                        help="learning rate schedule: step (StepLR) or cosine (CosineAnnealingLR "
                             "over --steps down to --lr-min)")
    parser.add_argument("--lr-min", type=float, default=1e-5,
                        help="final learning rate for --lr-schedule cosine")
    parser.add_argument("--lr-gamma", type=float, default=0.99,
                        help="learning rate decay applied every --lr-every steps")
    parser.add_argument("--lr-every", type=int, default=2000)
    parser.add_argument("--lambda-score", type=float, default=0.7,
                        help="weight of the search score against the game result")
    parser.add_argument("--score-weight", type=float, default=0.0,
                        help="weight of a Huber term on the score itself, on top of the "
                             "win-rate loss. 0, the default, is the loss the first three "
                             "generations used. Non-zero pulls the output range back out to "
                             "where the search needs it; see training/model.py")
    parser.add_argument("--ft-dim", type=int, default=model_module.FT_DIM,
                        help="feature transformer width per perspective. The engine has to be "
                             "built for the same number (-DLUNA_TRANSFORMED_DIM) or it will "
                             "refuse the exported file")
    parser.add_argument("--l1-out", type=int, default=model_module.L1_OUT,
                        help="first hidden layer output width. The engine has to be built "
                             "for the same width or it will refuse the exported file")
    parser.add_argument("--l2-out", type=int, default=model_module.L2_OUT,
                        help="second hidden layer output width. The engine has to be built "
                             "for the same width or it will refuse the exported file")
    parser.add_argument("--skip-l1", action="store_true",
                        help="concatenate L1 activations with L2 activations at the output "
                             "layer (writes NNUE v2 format)")
    parser.add_argument("--pairwise-ft", action="store_true",
                        help="multiply paired halves of each feature transformer perspective "
                             "before L1 (requires even --ft-dim; writes NNUE v2 format)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-samples", type=int, default=1 << 20,
                        help="samples read at a time and shuffled together")

    parser.add_argument("--val-data", nargs="+",
                        help="held-out .bin files from a datagen run with a different --seed. "
                             "Not a split of --data: positions from one game would land on "
                             "both sides and the measurement would leak")
    parser.add_argument("--val-samples", type=int, default=1 << 16,
                        help="how many held-out samples to measure on")
    parser.add_argument("--val-every", type=int, default=2000, help="steps between measurements")

    parser.add_argument("--save-every", type=int, default=2000, help="steps between checkpoints")
    parser.add_argument("--keep-every", type=int, default=50_000,
                        help="steps between checkpoints that are kept rather than replaced")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--export", help="also write a .nnue file every --save-every steps")
    parser.add_argument("--calibration-samples", type=int, default=4096,
                        help="positions from --data used to correct the quantized biases "
                             "on every --export. 0 exports without the correction")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="also keep an exponential moving average of the weights, "
                             "blended in after every step with this decay (0.999 averages "
                             "over roughly the last 1000 steps), and write it next to the "
                             "checkpoint as ema.pt. 0, the default, keeps none and leaves "
                             "the run exactly as it was without the option")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


# Arguments that decide the shape of the run rather than how it is driven.
# Changing one of these on a resume changes what is being trained, so they are
# taken from the checkpoint unless they were given again explicitly.
_STRUCTURAL = (
    "data",
    "batch_size",
    "seed",
    "chunk_samples",
    "ft_dim",
    "l1_out",
    "l2_out",
    "skip_l1",
    "pairwise_ft",
)


def merge_with_checkpoint(args, saved: dict, given: set[str]) -> argparse.Namespace:
    for key, value in saved.items():
        if key in given:
            continue
        if hasattr(args, key):
            setattr(args, key, value)
    for key in _STRUCTURAL:
        if key in given and key in saved and getattr(args, key) != saved[key]:
            print(
                f"warning: --{key.replace('_', '-')} differs from the checkpoint "
                f"({saved[key]!r} -> {getattr(args, key)!r}); the data order will not "
                "match the stopped run",
                file=sys.stderr,
            )
    return args


def explicitly_given(argv: list[str]) -> set[str]:
    return {
        token.lstrip("-").split("=")[0].replace("-", "_")
        for token in argv
        if token.startswith("--")
    }


def to_device(batch: dataset.Batch, device: torch.device):
    pin = device.type == "cuda"

    def move(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.as_tensor(array, dtype=dtype)
        if pin:
            tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=pin)

    return (
        move(batch.black, torch.int64),
        move(batch.white, torch.int64),
        move(batch.side_to_move, torch.float32),
        move(batch.score, torch.float32),
        move(batch.result, torch.float32),
    )


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    given = explicitly_given(argv)

    run_dir = Path(args.run)
    run_dir.mkdir(parents=True, exist_ok=True)

    state = None
    if args.resume:
        path = checkpoint.latest(run_dir)
        if path is None:
            print(f"{run_dir}: nothing to resume from", file=sys.stderr)
            return 1
        state = checkpoint.load(path)
        args = merge_with_checkpoint(args, state["args"], given)
        print(f"resuming {path} at step {state['step']}")

    if not args.data:
        print("--data is required for a new run", file=sys.stderr)
        return 1

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed & 0xFFFFFFFF)

    net = model_module.HalfKP(
        ft_dim=args.ft_dim,
        l1_out=args.l1_out,
        l2_out=args.l2_out,
        skip_l1=args.skip_l1,
        pairwise_ft=args.pairwise_ft,
    ).to(device)
    # Two optimizers because the feature transformer's gradient is sparse and
    # everything else's is not. SparseAdam only touches the rows a batch
    # actually used; plain Adam would rewrite all 32 million every step.
    dense = [value for name, value in net.named_parameters() if name != "ft.weight"]
    optimizer = torch.optim.Adam(dense, lr=args.lr)
    sparse_optimizer = torch.optim.SparseAdam([net.ft.weight], lr=args.lr)
    def make_scheduler(opt: torch.optim.Optimizer):
        if args.lr_schedule == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.steps), eta_min=args.lr_min
            )
        return torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_every, gamma=args.lr_gamma)

    scheduler = make_scheduler(optimizer)
    sparse_scheduler = make_scheduler(sparse_optimizer)
    loader = dataset.StreamingLoader(
        args.data,
        batch_size=args.batch_size,
        chunk_samples=args.chunk_samples,
        seed=args.seed,
    )

    # The average is the network as it would be with the last ~1/(1-decay)
    # steps' noise taken out. If the short runs win because the learning rate
    # is still large when a long run is stopped (docs/next-phases.md, phase
    # 10), the average of a long run should play like a short one. It reads
    # no random numbers and does not touch the trained weights, so a run with
    # it is the same run as one without.
    ema = None
    if args.ema_decay > 0:
        ema = copy.deepcopy(net)
        for parameter in ema.parameters():
            parameter.requires_grad_(False)

    step = 0
    if state is not None:
        net.load_state_dict(state["model"])
        if ema is not None:
            if "ema" in state:
                ema.load_state_dict(state["ema"])
            else:
                ema.load_state_dict(state["model"])
                print("warning: the checkpoint has no average; starting it from the "
                      "current weights", file=sys.stderr)
        optimizer.load_state_dict(state["optimizer"])
        sparse_optimizer.load_state_dict(state["sparse_optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        sparse_scheduler.load_state_dict(state["sparse_scheduler"])
        loader.load_state_dict(state["loader"])
        checkpoint.restore_rng(state["rng"])
        step = state["step"]

    holdout = None
    if args.val_data:
        holdout = holdout_module.Holdout(
            args.val_data, args.batch_size, args.val_samples, to_device, device
        )

    # Positions for the quantized biases to be corrected against, read once.
    # Training data rather than held-out data: the correction is fitted here,
    # and a number fitted on the holdout could not then be measured there.
    # Like the holdout, this touches no random number generator and does not
    # move the loader, so a run with --export stays bit-identical to one
    # without it.
    calibration = None
    if args.export and args.calibration_samples:
        calibration = dataset.sample_evenly(args.data, args.calibration_samples)

    driver = control.Control(run_dir)
    # A leftover stop file from the run that just ended would stop this one on
    # its first step. Asking for a stop again is one command; noticing why a
    # fresh run exited instantly is ten minutes.
    driver.clear()
    driver.install_signal_handlers()

    log_path = run_dir / "log.jsonl"
    print(
        f"{len(loader.files):,} samples, {loader.batches_per_epoch():,} batches per epoch, "
        f"device {device}"
    )
    if holdout is not None:
        print(f"holdout: {holdout.count:,} samples from {', '.join(holdout.paths)}")
    else:
        print("no --val-data: the loss below is the training loss and says nothing about "
              "unseen positions")

    def log(record: dict) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def validate() -> None:
        if holdout is None:
            return
        record = {"step": step, **holdout.measure(net, args.lambda_score, args.score_weight)}
        print(
            f"  holdout   val loss {record['val_loss']:.6f}  "
            f"resid {record['val_resid']:.0f} (deciding) {record['val_resid_all']:.0f} (all)  "
            f"bias {record['val_bias']:+.0f}"
        )
        log(record)

    def snapshot() -> dict:
        payload = {
            "step": step,
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "sparse_optimizer": sparse_optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "sparse_scheduler": sparse_scheduler.state_dict(),
            "loader": loader.state_dict(),
            "rng": checkpoint.rng_state(),
            "args": vars(args),
        }
        if ema is not None:
            payload["ema"] = ema.state_dict()
        return payload

    def save() -> None:
        checkpoint.save(run_dir, snapshot(), keep_every=args.keep_every)
        if ema is None:
            return
        # The average on its own, shaped like a checkpoint ("model" and
        # "args"), so serialize.py, drift.py and baseline.py take it as one.
        average = {"step": step, "model": ema.state_dict(), "args": vars(args)}
        temporary = run_dir / "ema.pt.tmp"
        torch.save(average, temporary)
        os.replace(temporary, run_dir / "ema.pt")
        if args.keep_every and step and step % args.keep_every == 0:
            torch.save(average, run_dir / f"ema-{step:09d}.pt")

    def export_network() -> None:
        if not args.export:
            return
        quantized, clipped = quantize.quantize(net)
        if calibration is not None:
            report = quantize.correct_biases(
                quantized, net, calibration.black, calibration.white, calibration.side_to_move
            )
            print(f"  quantized mean error {report['before']:+.1f} -> {report['after']:+.1f} "
                  "engine points")
        quantize.write(quantized, args.export)
        total = sum(clipped.values())
        if total:
            print(f"  {total} weights had to be clipped to fit the quantization: {clipped}")

    running_loss = torch.zeros((), dtype=torch.float64, device=device)
    running_count = 0
    started = time.time()
    stopped_early = False

    # An explicit iterator, and every reason to stop checked before the next
    # batch is pulled. A `for batch in loader` loop that breaks afterwards has
    # already taken a batch out of the stream, and the checkpoint would then
    # say that batch was trained on when it was not: a resumed run would skip
    # it, and would no longer be the run that was stopped.
    batches = iter(loader)
    while step < args.steps:
        action = driver.poll()
        while action == control.PAUSE:
            # Checkpoint once on the way into the pause, then idle. The GPU is
            # free while this loop spins; the process is only holding its
            # place in the data.
            save()
            print(f"paused at step {step}; remove {driver.dir / control.PAUSE} to carry on")
            while driver.poll() == control.PAUSE:
                time.sleep(1.0)
            action = driver.poll()
            if action == control.RUN:
                print("resumed")
        if action == control.STOP:
            stopped_early = True
            break

        try:
            batch = next(batches)
        except StopIteration:
            print(f"ran out of data at step {step}")
            break

        black, white, stm, score, result = to_device(batch, device)
        prediction = net(black, white, stm)
        loss = model_module.loss(prediction, score, result, stm, args.lambda_score,
                                 args.score_weight)

        optimizer.zero_grad(set_to_none=True)
        sparse_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        sparse_optimizer.step()
        scheduler.step()
        sparse_scheduler.step()
        net.clip_weights()
        if ema is not None:
            # After the clip: a blend of weights that are all inside the
            # bounds stays inside them, so the average never needs its own.
            with torch.no_grad():
                for average, current in zip(ema.parameters(), net.parameters()):
                    average.lerp_(current, 1.0 - args.ema_decay)

        step += 1
        running_loss += loss.detach()
        running_count += 1

        if step % args.log_every == 0:
            average = float(running_loss.item()) / max(1, running_count)
            rate = step / max(1e-9, time.time() - started)
            record = {
                "step": step,
                "epoch": loader.epoch,
                "loss": average,
                "lr": scheduler.get_last_lr()[0],
                "steps_per_second": rate,
            }
            print(
                f"step {step:>8}  epoch {loader.epoch}  loss {average:.6f}  "
                f"lr {record['lr']:.2e}  {rate:.1f} steps/s"
            )
            log(record)
            running_loss.zero_()
            running_count = 0

        if step % args.val_every == 0:
            validate()

        if step % args.save_every == 0:
            save()
            export_network()

    save()
    export_network()
    # A last measurement whatever the step count landed on, so that a run that
    # was stopped by hand still ends with a number that can be compared. Unless
    # the loop just took one at this very step.
    if step % args.val_every != 0:
        validate()

    if stopped_early:
        print(f"stopped at step {step}. Carry on with:")
        print(f"  python -m training.train --run {run_dir} --resume")
    else:
        print(f"finished at step {step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
