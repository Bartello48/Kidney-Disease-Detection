import os
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from dotenv import load_dotenv

import nibabel as nib

import src.pipelines.preprocess_data as ppd

"""
script saves in /images folder each preprocessing stage for specified slice
"""

# from /src/kidney-disease-detection/
# "uv run python3 -m diagnostics.show_images case_id slice_id"

HU_MIN = -200
HU_MAX = 300
BOX_SIZE = 256
MARGIN = 20


def save_image(image, file_name: str, case: int, img_slice: int, vmin: float, vmax: float) -> None:
    plt.imsave(
        "imaging/images/" + f"case_{case:>05}_slice_{img_slice}_{file_name}.png",
        image,
        cmap="gray",
        vmin=vmin,
        vmax=vmax
    )


parser = argparse.ArgumentParser()
parser.add_argument("case_id")
parser.add_argument("slice_id")
args = parser.parse_args()

load_dotenv(override=True)
path = Path(os.getenv("DATABASE_PATH"))
image_path = path / f"case_{args.case_id:>05}/imaging.nii.gz"
mask_path = path / f"case_{args.case_id:>05}/segmentation.nii.gz"

if not image_path.exists() or not mask_path.exists():
    print("No such case present choose from [0:299],[400:588]")
    raise FileExistsError()

image = nib.load(image_path).get_fdata(dtype=np.float32)
mask = nib.load(mask_path).get_fdata().astype(np.uint8)

try:
    image_slice = image[:, :, int(args.slice_id)]
    mask_slice = mask[:, :, int(args.slice_id)]
except Exception as e:
    print(f"No such slice in given CT, {e}")
    raise IndexError from e

save_image(image_slice, "raw_slice", args.case_id, args.slice_id, -1025, 1500)
print("saved raw image")

image_slice, mask_slice = ppd.get_crop(
    MARGIN,
    image_slice,
    mask_slice,
    HU_MIN
)

save_image(image_slice, "cropped_slice", args.case_id, args.slice_id, -1025, 1500)
print("saved cropped image")

# image_slice = ppd.normalize_hu(
#     image_slice,
#     HU_MIN,
#     HU_MAX
# )

image_slice = np.clip(image_slice, HU_MIN, HU_MAX)

save_image(image_slice, "HU_cropped_slice", args.case_id, args.slice_id, None, None)
print("saved hu cropped image")

image_slice = (image_slice - HU_MIN) / (HU_MAX - HU_MIN)
image_slice = image_slice.astype(np.float32)

save_image(image_slice, "HU_normalized_slice", args.case_id, args.slice_id, None, None)
print("saved hu normalized image")

image_slice, _ = ppd.resize(
    image_slice,
    mask_slice,
    BOX_SIZE
)

save_image(image_slice.squeeze(0), "resized_slice", args.case_id, args.slice_id, None, None)
print("saved resized image")
