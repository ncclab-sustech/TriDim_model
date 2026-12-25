"""BCI-IV-2a leave-one-subject-out training and CUDA inference benchmarks."""

import argparse
import csv
import importlib.util
import math
import os
import random
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import zarr
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import models
from models import tridim

CONFIG = yaml.safe_load((ROOT / "configs/paper/full/BCIC2A_full.yaml").read_text())["params"]
METHODS = ("Full", "Flat_SL", "Flat_CL", "CBraMod", "EEGDeformer", "CrissCross")
SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]


def load_data(path, profile):
    group = zarr.open_group(str(path), mode="r")
    if (group.attrs["sampling_rate"], group.attrs["signal_unit"]) != (200, "uV"):
        raise ValueError("Expected raw microvolts at 200 Hz")
    if (group["signals"].shape != (5184, 22, 800)
            or not np.all(group["valid_time_samples"][:] == 800)
            or not np.all(group["channel_counts"][:] == 22)):
        raise ValueError("Expected 5,184 complete trials, each with 22 channels and 800 samples")
    subjects = group["subject_ids"][:].astype(str)
    labels = group["labels"][:].astype(np.int64)
    for subject in SUBJECTS:
        if np.bincount(labels[subjects == subject]).tolist() != [144] * 4:
            raise ValueError(f"Expected 144 trials per class for {subject}")
    count = 16 if profile else len(labels)
    x = torch.from_numpy(group["signals"][:count]).float()
    if not x.isfinite().all() or (x.std(2).amax(1) == 0).any():
        raise ValueError("Found non-finite or empty trials")
    return x, torch.from_numpy(labels), subjects


def split(subjects, fold, device):
    test = subjects == SUBJECTS[fold - 1]
    val = subjects == SUBJECTS[fold % 9]
    return [torch.as_tensor(np.flatnonzero(mask), device=device)
            for mask in (~(val | test), val, test)]


class Network(nn.Module):
    def __init__(self, name, weights):
        super().__init__()
        self.name = name
        if name == "CBraMod":
            from models.cbramod import CBraMod

            self.net = CBraMod()
            self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.net.proj_out = nn.Identity()
            self.head = nn.Linear(22 * 4 * 200, 4)
        elif name == "EEGDeformer":
            from models.EEGDeformer import Deformer

            self.net = Deformer(num_chan=22, num_time=800, temporal_kernel=11, num_kernel=64,
                                num_classes=4, depth=4, heads=16, mlp_dim=16, dim_head=16, dropout=0.5)
        else:
            cfg = SimpleNamespace(**CONFIG, seq_len=800, enc_in=22, num_class=4,
                                  readout_mode="flattened" if name.startswith("Flat") else "tri_axis",
                                  cbramod_attention=name == "CrissCross", renormalize_axis_fusion=True)
            self.net = tridim.Model(cfg)
            if name == "Flat_CL":
                # Initialize the same frontend and readout as Flat_SL before swapping encoders.
                self.net.encoder = tridim.FlattenedTransformer(
                    cfg.k_basis_dim, cfg.channel_basis_dim * cfg.t_basis_dim,
                    cfg.n_heads, cfg.t_layer, cfg.dropout, flatten_cl=True,
                )

    def forward(self, x):
        if self.name == "CBraMod":
            features = self.net((x / 100).reshape(len(x), 22, 4, 200))
            return self.head(features.flatten(1))
        std, mean = torch.std_mean(x, dim=2, correction=0, keepdim=True)
        x = (x - mean) / torch.where(std > 0, std, 1.0)
        return self.net(x if self.name == "EEGDeformer" else x.transpose(1, 2).contiguous())


def recipe(model, cuda):
    cfg = SimpleNamespace(**CONFIG, eval_every=1)
    params = model.parameters()
    if model.name == "CBraMod":
        cfg.learning_rate, cfg.weight_decay, cfg.batch_size = 5e-5, 0.05, 64
        cfg.train_epochs, cfg.patience, cfg.eval_every = 50, None, 5
        cfg.label_smoothing, cfg.gradient_clip_norm, cfg.use_cosine_scheduler = 0, 0.8, False
        params = [{"params": model.net.parameters()}, {"params": model.head.parameters(), "lr": 5e-4}]
    elif model.name == "EEGDeformer":
        cfg.optimizer, cfg.learning_rate, cfg.weight_decay = "Adam", 1e-4, 0
        cfg.batch_size, cfg.train_epochs, cfg.patience = 32, 10, 3
        cfg.warmup_epochs = cfg.eta_min = cfg.label_smoothing = cfg.gradient_clip_norm = 0
    optimizer = getattr(torch.optim, cfg.optimizer)(
        params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=cuda,
    )
    return cfg, optimizer


def learning_rate(cfg, epoch):
    warmup = cfg.warmup_epochs
    if epoch <= warmup:
        return cfg.learning_rate * epoch / warmup
    start = warmup or 1
    ratio = (epoch - start) / (cfg.train_epochs - warmup)
    return cfg.eta_min + (cfg.learning_rate - cfg.eta_min) * (1 + math.cos(math.pi * ratio)) / 2


def capture(backward):
    """Capture only the forward/backward pass, keeping optimizer updates outside the graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = backward()

    def replay():
        graph.replay()
        return loss

    return replay


def train(model, x, y, indices, seed, eager):
    train_ids, val_ids, test_ids = indices
    cfg, optimizer = recipe(model, x.is_cuda)
    shuffle = torch.Generator(device=x.device).manual_seed(seed)
    batch = train_ids[:cfg.batch_size].clone()
    bf16 = x.is_cuda and model.name != "EEGDeformer" and torch.cuda.is_bf16_supported()

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False)

    def backward():
        model.zero_grad(set_to_none=True)
        with autocast():
            loss = F.cross_entropy(model(x[batch]), y[batch], label_smoothing=cfg.label_smoothing)
        loss.backward()
        if cfg.gradient_clip_norm:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm, foreach=True)
        return loss.detach()

    @torch.no_grad()
    def predict(ids):
        model.eval()
        with autocast():
            logits = torch.cat([model(x[i]) for i in ids.split(32)])
        if not logits.isfinite().all():
            raise ValueError("Non-finite predictions")
        return logits.argmax(1)

    model.train()
    step = capture(backward) if bf16 and not eager else backward
    best, best_epoch = -1, 0
    for epoch in range(1, cfg.train_epochs + 1):
        if cfg.use_cosine_scheduler:
            optimizer.param_groups[0]["lr"] = learning_rate(cfg, epoch)
        model.train()
        order = torch.randperm(len(train_ids), device=x.device, generator=shuffle)
        total = x.new_zeros(())
        for ids in train_ids[order].split(cfg.batch_size):
            batch.copy_(ids)
            total.add_(step())
            optimizer.step()
        if not total.isfinite():
            raise ValueError(f"Non-finite training loss at epoch {epoch}")
        if epoch % cfg.eval_every:
            continue
        accuracy = (predict(val_ids) == y[val_ids]).float().mean().item()
        if accuracy > best:
            best, best_epoch = accuracy, epoch
            state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        if cfg.patience and epoch - best_epoch >= cfg.patience:
            break

    model.load_state_dict(state)
    pred = predict(test_ids)
    cm = torch.bincount(4 * y[test_ids] + pred, minlength=16).reshape(4, 4).cpu().numpy()
    acc = cm.trace() / cm.sum()
    f1 = (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
    # Every held-out subject has equal support for the four classes.
    return dict(best_epoch=best_epoch, accuracy=acc, macro_f1=f1, kappa=(acc - 0.25) / 0.75)


def time_batch(model, x):
    for _ in range(20):
        model(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(40):
            model(x)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 40)
    return statistics.median(times)


@torch.no_grad()
def profile(model, x):
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    if not model(x[:1]).isfinite().all():
        raise ValueError("Non-finite predictions")
    with FlopCounterMode(display=False) as counter:
        model(x[:1])
    latency = time_batch(model, x[:1])
    for _ in range(5):
        model(x)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    batch_ms = time_batch(model, x)
    peak = torch.cuda.max_memory_allocated()
    return dict(params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                flops_per_trial=counter.get_total_flops(), latency_ms=latency,
                batch16_ms=batch_ms, trials_per_second=16000 / batch_ms,
                peak_mib=peak / 2**20, additional_mib=(peak - base) / 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to BCIC2A.zarr")
    parser.add_argument("--models", nargs="+", choices=METHODS, default=["Full"])
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 10), default=range(1, 10))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upstream", type=Path, default=ROOT / "pretraining/upstream")
    parser.add_argument("--weights", type=Path, help="CBraMod pretrained_weights.pth")
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph capture")
    parser.add_argument("--profile", action="store_true", help="Benchmark FP32 inference instead of training")
    args = parser.parse_args()
    if not args.data:
        if not os.getenv("TRIDIM_DATA_ROOT"):
            parser.error("Set TRIDIM_DATA_ROOT or supply --data")
        args.data = Path(os.environ["TRIDIM_DATA_ROOT"]) / "BCIC2A_wsn/BCIC2A.zarr"
    for name, repo in [("CBraMod", "CBraMod"), ("EEGDeformer", "EEG-Deformer")]:
        if name in args.models:
            path = args.upstream / repo / "models"
            if not path.is_dir():
                parser.error(f"Missing {path}. See --upstream")
            models.__path__.append(str(path.resolve()))
    if "CBraMod" in args.models and not (args.weights and args.weights.is_file()):
        parser.error("Supply the pretrained CBraMod checkpoint with --weights")
    if "EEGDeformer" in args.models and importlib.util.find_spec("einops") is None:
        parser.error("Install einops for EEGDeformer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.profile:
        if device.type != "cuda":
            parser.error("--profile requires CUDA")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, subjects = load_data(args.data, args.profile)
    x = x.to(device)
    if not args.profile:
        y = y.to(device)
    writer = None
    for name in args.models:
        for fold in ([None] if args.profile else args.folds):
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            model = Network(name, args.weights).to(device)
            row = dict(model=name, seed=args.seed)
            if args.profile:
                row.update(profile(model, x))
            else:
                row.update(test=SUBJECTS[fold - 1], val=SUBJECTS[fold % 9])
                row.update(train(model, x, y, split(subjects, fold, device), args.seed, args.eager))
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
            del model


if __name__ == "__main__":
    main()
