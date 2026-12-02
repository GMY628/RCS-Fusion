import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ImagePathDataset(Dataset):
    """Paired A/B images, with optional independently sampled mismatches."""

    def __init__(self, source_a, source_b, pair_list=None, image_size=None, negatives=False):
        self.source_a = Path(source_a)
        self.source_b = Path(source_b)
        self.image_size = image_size
        self.negatives = negatives
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        names = {
            path.name for path in self.source_a.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
            and (self.source_b / path.name).is_file()
        }
        if pair_list is None:
            self.names = sorted(names)
        else:
            lines = Path(pair_list).read_text(encoding="utf-8-sig").splitlines()
            self.names = [line.strip() for line in lines if line.strip()]
            if len(set(self.names)) != len(self.names):
                raise ValueError("The pair list contains duplicate image names.")
            missing = set(self.names) - names
            if missing:
                raise ValueError(f"Missing paired files: {', '.join(sorted(missing)[:5])}")
        if len(self.names) < (2 if negatives else 1):
            raise ValueError("No matched image pairs, or fewer than two pairs for ranking.")

    def __len__(self):
        return len(self.names)

    def _load(self, directory, index):
        with Image.open(directory / self.names[index]) as image:
            image = image.convert("L")
            if self.image_size is not None:
                image = image.resize(self.image_size, Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).unsqueeze(0)

    def _mismatch(self, index):
        sample = random.randrange(len(self.names) - 1)
        return sample + (sample >= index)

    def __getitem__(self, index):
        a, b = self._load(self.source_a, index), self._load(self.source_b, index)
        if a.shape != b.shape:
            raise ValueError(f"Source dimensions differ for {self.names[index]}.")
        if not self.negatives:
            return a, b
        return a, b, self._load(self.source_a, self._mismatch(index)), self._load(self.source_b, self._mismatch(index))
