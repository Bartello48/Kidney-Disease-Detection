import os
import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from dotenv import load_dotenv

import nibabel as nib

import src.pipelines.preprocess_data as ppd

"""
saves preprocessed slice with colourfull mask overlayed to images foder
"""


def main(
    case_id: int,
    slice_id: int,
    hu_min: int,
    hu_max: int,
    margin: int,
    box_size: int,
    erase_non_roi: bool
) -> None:
    load_dotenv(override=True)
    path = Path(os.getenv('DATABASE_PATH'))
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

    image_slice, mask_slice = ppd.get_crop(
        margin,
        image_slice,
        mask_slice,
        hu_min
    )

    image_slice = ppd.normalize_hu(
        image_slice,
        hu_min,
        hu_max
    )

    image_slice, mask_slice = ppd.resize(
        image_slice,
        mask_slice,
        box_size
    )

    output_path = Path('src/imaging/images') / f"case_{case_id}_slice_{slice_id}_{hu_min}_{hu_max}_overlay.png"
    image = image_slice.squeeze().numpy()
    mask = mask_slice.squeeze().numpy()

    image_rgb = np.stack([image, image, image], axis=-1)

    result = image_rgb.copy()
    if erase_non_roi:
        result[mask == 0] = [0, 0, 0]
    # tumor
    red = np.array([1.0, 0.0, 0.0])
    result[mask == 2] = (
        0.7 * image_rgb[mask == 2] +
        0.3 * red
    )
    # cyst
    orange = np.array([1.0, 0.5, 0.0])
    result[mask == 3] = (
        0.7 * image_rgb[mask == 3] +
        0.3 * orange
    )

    plt.imsave(output_path, np.clip(result, 0, 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("slice_id")
    parser.add_argument(
        '--hu-min', default=-200, type=int,
        help='specify minimum hu value for clipping'
    )
    parser.add_argument(
        '--hu-max', default=300, type=int,
        help='specify maximum hu value for clipping'
    )
    parser.add_argument(
        '--margin', default=20, type=int,
        help='specify margin around the ROI'
    )
    parser.add_argument(
        '--box-size', default=256, type=int,
        help='specify resized image pixel dimention'
    )
    parser.add_argument(
        '--erase-non-roi',
        action='store_true',
    )
    args = parser.parse_args()
    main(
        args.case_id,
        args.slice_id,
        args.hu_min,
        args.hu_max,
        args.margin,
        args.box_size,
        args.erase_non_roi
    )
