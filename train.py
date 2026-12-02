import argparse
from collections import Counter
from datetime import datetime
from functools import partial
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from models.adapter_final import FeatureAdaptor
from models.fusion import FusionNet
from models.shared_token_encoder import SharedTokenEncoder, shared_encoder_loss
from utils.dataset import ImagePathDataset
from utils.dino_clip_extractor import CLIP_MODEL, DINO_MODEL, extract_relation_features
from utils.loss import (
    WarmFusionLoss, fused_ranking_loss, relation_fusion_loss, relation_weight, source_ranking_loss,
)


def add_data_options(parser):
    parser.add_argument("--source-a", "--ir-dir", type=Path, default=Path("data/MSRS_train/ir"))
    parser.add_argument("--source-b", "--vis-dir", type=Path, default=Path("data/MSRS_train/vi"))
    parser.add_argument("--pair-list", type=Path, help="One exact paired filename per line.")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dino-model", default=DINO_MODEL)
    parser.add_argument("--clip-model", default=CLIP_MODEL)


def make_loader(args, negatives=False):
    dataset = ImagePathDataset(
        args.source_a, args.source_b, args.pair_list,
        image_size=(args.image_size, args.image_size), negatives=negatives,
    )
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                      pin_memory=torch.device(args.device).type == "cuda")


def get_features(args):
    return partial(
        extract_relation_features, device=args.device, dino_model=args.dino_model, clip_model=args.clip_model
    )


def run_stage(name, epochs, trainable, loader, step, device, *, on_epoch_end=None):
    optimizer = torch.optim.AdamW(trainable.parameters(), lr=3e-4, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    for epoch in range(1, epochs + 1):
        totals = {}
        for batch_index, batch in enumerate(loader, start=1):
            images = [image.to(device, non_blocking=True) for image in batch]
            optimizer.zero_grad(set_to_none=True)
            loss, parts = step(*images)
            loss.backward()
            optimizer.step()
            if epoch == 1 and batch_index == 1:
                print(f"{name}: first batch updated ({batch_index}/{len(loader)})", flush=True)
            for key, value in parts.items():
                contribution = value.detach() * images[0].size(0)
                totals[key] = totals.get(key, 0) + contribution
        scheduler.step()
        means = " ".join(f"{key}={value.item() / len(loader.dataset):.6f}" for key, value in totals.items())
        print(f"{name} {epoch}/{epochs} | {means}", flush=True)
        if on_epoch_end is not None:
            on_epoch_end(epoch)


def warm_step(fusion, loss_fn, a, b):
    loss = loss_fn(a, b, fusion(a, b))
    return loss, {"Lwarm": loss}


STAGE_RULES = {
    "warmup": ("warmup_epochs", "fusion", ()),
    "adapter_bootstrap": ("bootstrap_epochs", "adapter", ()),
    "gshr": ("gshr_epochs", "gshr", ("adapter",)),
    "adapter_init": ("adapter_init_epochs", "adapter", ("fusion", "gshr")),
    "adapter": ("adapter_epochs", "adapter", ("fusion", "adapter", "gshr")),
    "fusion": ("fusion_epochs", "fusion", ("fusion", "adapter", "gshr")),
}


def build_stage_plan(args):
    if args.warmup_from is not None:
        return [("warmup", "warmup")]
    default = ["warmup", "adapter_bootstrap", "gshr", "adapter_init", "alternating"]
    stages = args.stages if args.stages is not None else default
    counts = Counter()
    plan = []
    round_id = 0
    for stage in stages:
        if stage == "alternating":
            for _ in range(args.rounds):
                round_id += 1
                plan.extend((stage, f"round_{round_id}_{stage}") for stage in ("adapter", "fusion"))
            continue
        if stage == "adapter_bootstrap" and not args.bootstrap_epochs and args.stages is None:
            continue
        counts[stage] += 1
        name = stage if counts[stage] == 1 else f"{stage}_{counts[stage]}"
        plan.append((stage, name))
    return plan


def checkpoint_components(checkpoint):
    if "trained_components" in checkpoint:
        return checkpoint["trained_components"]
    stage = checkpoint.get("stage", "")
    if stage == "warmup" or "EncoderIR" in checkpoint:
        return ("fusion",)
    if stage == "adapter_bootstrap":
        return ("fusion", "adapter")
    if stage in ("gshr", "adapter_init") or stage.startswith("round_"):
        return ("fusion", "adapter", "gshr")
    if "model" in checkpoint and "encoder_config" in checkpoint:
        return ("gshr",)
    return tuple(name for name in ("fusion", "adapter", "gshr") if name in checkpoint)


class PaperTraining:
    def __init__(self, fusion, adapter, shared, features, device):
        self.fusion = fusion
        self.adapter = adapter
        self.shared = shared
        self.features = features
        self.warm_step = partial(warm_step, fusion, WarmFusionLoss().to(device))

    def set_trainable(self, module):
        for model in (self.fusion, self.adapter, self.shared):
            enabled = model is module
            model.train(enabled).requires_grad_(enabled)
            model.zero_grad(set_to_none=True)

    def shared_step(self, a, b):
        with torch.no_grad():
            maps = self.features(a, b)
            pair = self.adapter(maps["A"], maps["B"])
        loss = shared_encoder_loss(self.shared, pair.z_a, pair.z_b)
        return loss, {"LG": loss}

    def adapter_step(self, a, b, a_negative, b_negative, *, source_only=False):
        with torch.no_grad():
            fused = None if source_only else self.fusion(a, b)
            maps = self.features(torch.cat((a, a_negative)), torch.cat((b, b_negative)), fused)
        y_a, y_a_negative = self.adapter.align(maps["A"]).chunk(2, dim=0)
        y_b, y_b_negative = self.adapter.align(maps["B"]).chunk(2, dim=0)
        pairs = (
            self.adapter.encode_pair(y_a, y_b),
            self.adapter.encode_pair(y_a, y_b_negative),
            self.adapter.encode_pair(y_a_negative, y_b),
        )
        weights = [relation_weight(pair) for pair in pairs]
        source_loss = source_ranking_loss(pairs, weights)
        if source_only:
            return source_loss, {"Lssr": source_loss}

        z_f = self.adapter.encode_fused(self.adapter.align(maps["F"]))
        fused_loss = fused_ranking_loss(pairs, weights, z_f, self.shared)
        return source_loss + fused_loss, {"Lssr": source_loss, "Lsfr": fused_loss}

    def fusion_step(self, a, b):
        maps = self.features(a, b, self.fusion(a, b))
        with torch.no_grad():
            relation = self.adapter(maps["A"], maps["B"])
        z_f = self.adapter.encode_fused(self.adapter.align(maps["F"]))
        loss, parts = relation_fusion_loss(relation, z_f, self.shared)
        return loss, {"Lrel": loss, **parts}


def main():
    parser = argparse.ArgumentParser(description="Train RCS Fusion")
    add_data_options(parser)
    parser.add_argument("--backbone", choices=("transformer",), default="transformer")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument(
        "--stages", nargs="+", choices=(*STAGE_RULES, "alternating"),
        help="Run these stages in the given order. Omit to run the full schedule.",
    )
    parser.add_argument(
        "--from-checkpoint", type=Path, action="append", default=[],
        help="Load trained components before running the selected stages. Later files override matching components.",
    )
    parser.add_argument(
        "--warmup-from", type=Path,
        help="Load FusionNet weights and run only the requested number of warm-up epochs.",
    )
    parser.add_argument("--bootstrap-epochs", type=int, default=1)
    parser.add_argument("--gshr-epochs", type=int, default=1)
    parser.add_argument("--adapter-init-epochs", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--adapter-epochs", type=int, default=30)
    parser.add_argument("--fusion-epochs", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints_fusion"))
    args = parser.parse_args()
    counts = (args.image_size, args.batch_size, args.warmup_epochs, args.gshr_epochs,
              args.adapter_init_epochs, args.rounds, args.adapter_epochs, args.fusion_epochs)
    if min(counts) < 1 or args.bootstrap_epochs < 0:
        parser.error("Sizes and stage durations must be positive; bootstrap may be zero.")
    if args.warmup_from is not None and (args.stages is not None or args.from_checkpoint):
        parser.error("--warmup-from is a shortcut and cannot be combined with --stages or --from-checkpoint.")

    plan = build_stage_plan(args)
    sources = {}
    paths = [args.warmup_from] if args.warmup_from is not None else args.from_checkpoint
    for path in paths:
        if not path.is_file():
            parser.error(f"Checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        components = checkpoint_components(checkpoint)
        if args.warmup_from is not None:
            components = ("fusion",) if "fusion" in components else ()
        if not components:
            parser.error(f"No compatible trained components in {path}")
        sources.update({name: (path, checkpoint) for name in components})

    available = set(sources)
    for stage, name in plan:
        duration, produces, requires = STAGE_RULES[stage]
        if not getattr(args, duration):
            parser.error(f"Selected stage {name} needs a positive --{duration.replace('_', '-')}.")
        missing = set(requires) - available
        if stage == "gshr" and args.stages is None and not args.bootstrap_epochs:
            # The original no-bootstrap schedule pretrains Gshr with the initialized LFA.
            missing.discard("adapter")
        if missing:
            parser.error(
                f"{name} needs trained {', '.join(sorted(missing))}; "
                "load a checkpoint or add the producing stages first."
            )
        available.add(produces)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    source_loader = make_loader(args)
    ranking_stages = {"adapter_bootstrap", "adapter_init", "adapter"}
    needs_negatives = any(stage in ranking_stages for stage, _ in plan)
    ranking_loader = make_loader(args, negatives=True) if needs_negatives else None
    print(f"Training on {len(source_loader.dataset)} matched pairs.", flush=True)
    device = torch.device(args.device)
    fusion = (
        FusionNet.from_checkpoint(sources["fusion"][1], device)
        if "fusion" in sources else FusionNet(args.width, args.depth).to(device)
    )
    adapter = FeatureAdaptor().to(device)
    if "adapter" in sources:
        adapter.load_state_dict(sources["adapter"][1]["adapter"])
    encoder_config = {"embed_dim": adapter.embed_dim}
    if "gshr" in sources:
        saved = sources["gshr"][1]
        encoder_config = saved["encoder_config"]
    shared = SharedTokenEncoder(**encoder_config).to(device)
    if "gshr" in sources:
        shared.load_state_dict(saved["gshr"] if "gshr" in saved else saved["model"])

    for component, (path, _) in sources.items():
        print(f"Loaded {component} from {path}", flush=True)
    print(f"Stages: {', '.join(name for _, name in plan)}", flush=True)
    output = args.output_dir / datetime.now().strftime("RCS_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    print(f"Checkpoints: {output}", flush=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["from_checkpoint"] = [str(path) for path in args.from_checkpoint]
    training = PaperTraining(fusion, adapter, shared, get_features(args), device)
    components = {"fusion": fusion, "adapter": adapter, "gshr": shared}
    steps = {
        "warmup": training.warm_step,
        "adapter_bootstrap": partial(training.adapter_step, source_only=True),
        "gshr": training.shared_step,
        "adapter_init": training.adapter_step,
        "adapter": training.adapter_step,
        "fusion": training.fusion_step,
    }
    trained = set(sources)

    def save_stage(name, epoch, path):
        state = {component: components[component].state_dict() for component in sorted(trained)}
        torch.save({
            **state, "stage": name, "epoch": epoch, "trained_components": sorted(trained),
            "fusion_config": fusion.config, "encoder_config": encoder_config, "training_config": config,
        }, path)
        print(f"Saved {path}", flush=True)

    for stage, name in plan:
        duration, component, _ = STAGE_RULES[stage]
        epochs = getattr(args, duration)
        model = components[component]
        loader = ranking_loader if stage in ranking_stages else source_loader
        training.set_trainable(model)
        trained.add(component)

        def save_epoch(epoch):
            if epoch == epochs:
                save_stage(name, epoch, output / f"{name}.pth")
            elif epoch % 10 == 0:
                save_stage(name, epoch, output / f"{name}_epoch_{epoch:03d}.pth")

        run_stage(name, epochs, model, loader, steps[stage], device, on_epoch_end=save_epoch)


if __name__ == "__main__":
    main()
