from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils.image_augmentations import ImageAugmentation

import matplotlib.pyplot as plt


class Kits23Dataset(Dataset):
    def __init__(
        self,
        data_slices: list[str],
        slices: int,
        augment: bool = False
    ) -> None:
        self._data = data_slices
        self._slices = slices
        self._augment_data = augment

        self.transform = ImageAugmentation(
            rotation=10,
            translation=0.03,
            scale=(0.98, 1.02),
            spacial_probability=0.5,
            intensity_scale=(0.95, 1.05),
            intensity_shift=(-0.02, 0.02),
            intensity_probability=0.5,
            noise=0.0
        )

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> tuple[torch.tensor, torch.tensor]:
        """
        return value:
        python tuple,
        first value (image): torch tensor of size [1, 256, 256]
        second value (label): torch tensor of size [2]
        """
        indexes = [i for i in range(index - self._slices // 2, index + self._slices // 2 + 1)]
        for i in range(len(indexes)):
            if indexes[i] < 0 or indexes[i] > len(self._data) - 1:
                indexes[i] = indexes[len(indexes) - i - 1]
            if indexes[i] < 0 or indexes[i] > len(self._data) - 1:
                indexes[i] = index
        paths = [Path(self._data[idx]) for idx in indexes]

        if len(paths) > 1:
            middle = len(paths) // 2
            case_id = int(paths[middle].stem.split('_')[1])
            for i in range(1, middle + 1):
                case_low = int(paths[middle - i].stem.split('_')[1])
                case_high = int(paths[middle + i].stem.split('_')[1])
                if case_low != case_id and case_high != case_id:
                    paths[middle - i] = paths[middle]
                    paths[middle + i] = paths[middle]
                elif case_low != case_id:
                    paths[middle - i] = paths[middle + i]
                elif case_high != case_id:
                    paths[middle + i] = paths[middle - i]

        samples = [
            torch.load(
                sample_path,
                weights_only=True
            ) for sample_path in paths
        ]
        middle = len(samples) // 2
        images = []
        for sample in samples:
            image = sample['image']
            if image.ndim == 3 and image.shape[0] == 1:
                image = image.squeeze(0)
            images.append(image)
        images = torch.stack(images, dim=0)

        # data augmentation
        if self._augment_data:
            images = self.transform.augment(images)

        tumor_present = torch.any(samples[middle]['mask'] == 2)
        cyst_present = torch.any(samples[middle]['mask'] == 3)

        labels = torch.tensor(
            [tumor_present, cyst_present],
            dtype=torch.float32
        )

        return images, labels

    def get_slice(self, index: int) -> tuple[torch.tensor, torch.tensor, int, int]:
        sample = torch.load(
            Path(self._data[index]),
            weights_only=True
        )
        return sample['image'], sample['mask'], sample['case_id'], sample['slice_id']

    def save_image(self, index: int, path: str = 'diagnostics/images') -> None:
        path = Path(path)
        path.mkdir(
            parents=True,
            exist_ok=True
        )
        image, _, case_id, slice_id = self.get_slice(index)
        print(f"image case: {case_id}")
        path = path / f"case_{case_id}_slice_{slice_id}_image.png"
        plt.imsave(
            path,
            image.squeeze(0),
            cmap='gray'
        )
        print(f"saved image as png file at: {path}")

    def save_map(self, index: int, path: str = 'diagnostics/images') -> None:
        path = Path(path)
        path.mkdir(
            parents=True,
            exist_ok=True
        )
        _, mask, case_id, slice_id = self.get_slice(index)
        path = path / f"case_{case_id}_slice_{slice_id}_mask.png"
        plt.imsave(
            path,
            mask,
            cmap='gray'
        )
        print(f"saved mask as png file at: {path}")

    def overlay_mask(self, index: int, path: str = 'diagnostics/images') -> None:
        path = Path(path)
        path.mkdir(
            parents=True,
            exist_ok=True
        )
        image, mask, case_id, slice_id = self.get_slice(index)
        path = path / f"case_{case_id}_slice_{slice_id}_overlay.png"

        image = image.squeeze().numpy()
        mask = mask.squeeze().numpy()

        image_rgb = np.stack([image, image, image], axis=-1)

        result = image_rgb.copy()
        result[mask == 0] = [0, 0, 0]
        orange = np.array([1.0, 0.5, 0.0])
        result[mask == 2] = (
            0.2 * image_rgb[mask == 2] +
            0.8 * orange
        )
        red = np.array([1.0, 0.0, 0.0])
        result[mask == 3] = (
            0.2 * image_rgb[mask == 3] +
            0.8 * red
        )

        plt.imsave(path, np.clip(result, 0, 1))
