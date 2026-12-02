import argparse
from pathlib import Path

import torch

from models.adapter_final import FeatureAdaptor
from models.shared_token_encoder import SharedTokenEncoder, shared_encoder_loss
from train import add_data_options, get_features, make_loader, run_stage


def main():
    parser = argparse.ArgumentParser(description="Pretrain Gshr with a frozen paper-version LFA.")
    add_data_options(parser)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/shared_encoder/gshr.pth"))
    args = parser.parse_args()
    if min(args.epochs, args.image_size, args.batch_size, args.hidden_dim) < 1:
        parser.error("Sizes and epochs must be positive.")
    if args.output.resolve() == args.adapter_checkpoint.resolve():
        parser.error("--output must differ from --adapter-checkpoint.")

    torch.manual_seed(args.seed)
    loader = make_loader(args)
    device = torch.device(args.device)
    features = get_features(args)
    adapter = FeatureAdaptor().to(device).eval().requires_grad_(False)
    checkpoint = torch.load(args.adapter_checkpoint, map_location="cpu", weights_only=True)
    adapter.load_state_dict(checkpoint.get("adapter", checkpoint))
    config = {"embed_dim": adapter.embed_dim, "hidden_dim": args.hidden_dim}
    shared = SharedTokenEncoder(**config).to(device)

    def step(a, b):
        with torch.no_grad():
            maps = features(a, b)
            pair = adapter(maps["A"], maps["B"])
        loss = shared_encoder_loss(shared, pair.z_a, pair.z_b)
        return loss, {"LG": loss}

    run_stage("gshr", args.epochs, shared, loader, step, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": shared.state_dict(), "encoder_config": config,
                "adapter_checkpoint": str(args.adapter_checkpoint), "dino_model": args.dino_model,
                "clip_model": args.clip_model}, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
