import torch
import torchvision.transforms.functional as functional
from torchvision.transforms import InterpolationMode


class ImageAugmentation:
    def __init__(
        self,
        rotation=10,
        translation=0.05,
        scale=(0.95, 1.05),
        spacial_probability=0.5,
        intensity_scale=(0.95, 1.05),
        intensity_shift=(-0.02, 0.02),
        intensity_probability=0.5,
        noise=0.0,
    ) -> None:
        self.rotation = rotation
        self.translation = translation
        self.scale = scale
        self.spacial_probability = spacial_probability

        self.intensity_scale = intensity_scale
        self.intensity_shift = intensity_shift
        self.intensity_probability = intensity_probability

        self.noise = noise

    def augment(self, x: torch.tensor):
        """
        x -- stack of images in form of tensor of shape [n, 256, 256]
        """
        if x.ndim != 3:
            raise ValueError(f"Invlaid input shape: Expected [C,H,W], got {x.shape}")
        x = x.float()

        _, h, w = x.shape

        if torch.rand(()) < self.spacial_probability:
            angle = torch.empty(1).uniform_(
                -self.rotation, self.rotation
            ).item()

            max_dx = int(self.translation * w)
            max_dy = int(self.translation * h)

            dx = torch.randint(
                -max_dx, max_dx + 1, (1,)
            ).item() if max_dx > 0 else 0

            dy = torch.randint(
                -max_dy, max_dy + 1, (1,)
            ).item() if max_dy > 0 else 0

            scale = torch.empty(1).uniform_(
                *self.scale
            ).item()

            x = functional.affine(
                x,
                angle=angle,
                translate=[dx, dy],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0
            )

        if torch.rand(()) < self.intensity_probability:
            intensity_scale = torch.empty(1).uniform_(
                *self.intensity_scale
            ).item()

            intensity_shift = torch.empty(1).uniform_(
                *self.intensity_shift
            ).item()

            x = x * intensity_scale + intensity_shift

        if self.noise > 0:
            x = x + torch.rand_like(x) * self.noise

        return x
