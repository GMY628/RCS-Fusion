import argparse
from pathlib import Path

import torch
from PIL import Image

from models.fusion import FusionNet
from utils.dataset import ImagePathDataset


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Fuse paired images with a trained RCS FusionNet.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-a", "--ir-dir", type=Path, required=True)
    parser.add_argument("--source-b", "--vis-dir", type=Path, required=True)
    parser.add_argument("--pair-list", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--color-source", choices=("a", "b"), help="Copy chroma from this source.")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FusionNet.from_checkpoint(checkpoint, args.device).eval()
    dataset = ImagePathDataset(args.source_a, args.source_b, args.pair_list)
    output_names = [Path(name).with_suffix(".png").name for name in dataset.names]
    if len(set(output_names)) != len(output_names):
        parser.error("Paired input names must have unique stems for PNG export.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for index, name in enumerate(dataset.names):
        a, b = dataset[index]
        fused = model(a.unsqueeze(0).to(args.device), b.unsqueeze(0).to(args.device))
        pixels = fused[0, 0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        image = Image.fromarray(pixels)
        if args.color_source:
            source = args.source_a if args.color_source == "a" else args.source_b
            with Image.open(source / name) as original:
                _, cb, cr = original.convert("YCbCr").split()
            image = Image.merge("YCbCr", (image, cb, cr)).convert("RGB")
        image.save(args.output_dir / output_names[index])
    print(f"Saved {len(dataset)} fused images to {args.output_dir}")


if __name__ == "__main__":
    main()
