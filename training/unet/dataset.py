from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset


class MRIDataset(Dataset):
    def __init__(self, root, split, image_size=256):
        self.root = Path(root)
        self.image_size = image_size

        self.images = sorted(
            (self.root / "images" / split).glob("*.png")
        )

        self.mask_dir = self.root / "masks" / split

        if not self.images:
            raise RuntimeError(f"No images: {split}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / image_path.name

        image = cv2.imread(
            str(image_path), cv2.IMREAD_GRAYSCALE
        )

        mask = cv2.imread(
            str(mask_path), cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise RuntimeError(f"Invalid sample: {image_path}")

        size = (self.image_size, self.image_size)

        image = cv2.resize(
            image, size, interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask, size, interpolation=cv2.INTER_NEAREST
        )

        image = torch.from_numpy(image).float() / 255.0
        mask = torch.from_numpy(mask > 0).float()

        return image.unsqueeze(0), mask.unsqueeze(0)