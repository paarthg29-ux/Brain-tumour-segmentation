import os
import glob
import torch
from torch.utils.data import Dataset
import nibabel as nib
import numpy as np


class BraTS2DSliceDataset(Dataset):
    """
    BraTS 2020 2D slice dataset.

    Input:
        Channel 0 -> FLAIR
        Channel 1 -> T1ce

    Target:
        Binary Whole Tumor (WT)
        Any BraTS segmentation label > 0 is treated as tumor.

    Only axial slices containing enough tumor pixels are indexed.
    """

    def __init__(
        self,
        data_dir,
        min_tumor_pixels=50,
        max_cases=50
    ):
        self.data_dir = data_dir
        self.min_tumor_pixels = min_tumor_pixels

        # ---------------------------------------------------------
        # Find BraTS 2020 patient folders recursively
        # ---------------------------------------------------------
        self.case_dirs = sorted(
            glob.glob(
                os.path.join(
                    data_dir,
                    "**",
                    "BraTS20_Training_*"
                ),
                recursive=True
            )
        )

        print(f"Found {len(self.case_dirs)} patient folders.")

        # Limit number of patients for initial experiments
        if max_cases is not None:
            self.case_dirs = self.case_dirs[:max_cases]

        print(f"Using {len(self.case_dirs)} patient folders for this run.")

        self.slices = []

        # ---------------------------------------------------------
        # Index tumor-containing axial slices
        # ---------------------------------------------------------
        print("Indexing slices across dataset...")

        valid_cases = 0

        for case_dir in self.case_dirs:

            case_id = os.path.basename(case_dir)

            seg_path = os.path.join(
                case_dir,
                f"{case_id}_seg.nii"
            )

            if not os.path.exists(seg_path):
                print(f"WARNING: Missing segmentation: {seg_path}")
                continue

            try:
                seg_volume = nib.load(seg_path).get_fdata()
            except Exception as e:
                print(f"WARNING: Could not load {seg_path}: {e}")
                continue

            valid_cases += 1

            # Axial slices
            for z in range(seg_volume.shape[2]):

                tumor_pixels = np.sum(
                    seg_volume[:, :, z] > 0
                )

                if tumor_pixels >= self.min_tumor_pixels:
                    self.slices.append(
                        (case_dir, case_id, z)
                    )

        print(f"Valid cases: {valid_cases}")
        print(f"Total 2D training slices extracted: {len(self.slices)}")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):

        case_dir, case_id, z = self.slices[idx]

        # ---------------------------------------------------------
        # File paths
        # ---------------------------------------------------------
        flair_path = os.path.join(
            case_dir,
            f"{case_id}_flair.nii"
        )

        t1ce_path = os.path.join(
            case_dir,
            f"{case_id}_t1ce.nii"
        )

        seg_path = os.path.join(
            case_dir,
            f"{case_id}_seg.nii"
        )

        # ---------------------------------------------------------
        # Load volumes
        # ---------------------------------------------------------
        flair_volume = nib.load(flair_path).get_fdata()
        t1ce_volume = nib.load(t1ce_path).get_fdata()
        seg_volume = nib.load(seg_path).get_fdata()

        # Extract axial slice
        flair_slice = flair_volume[:, :, z].astype(np.float32)
        t1ce_slice = t1ce_volume[:, :, z].astype(np.float32)
        seg_slice = seg_volume[:, :, z]

        # ---------------------------------------------------------
        # Intensity normalization
        # ---------------------------------------------------------
        def normalize(img):

            mask = img > 0

            if mask.sum() > 0:

                mean = img[mask].mean()
                std = img[mask].std()

                img[mask] = (
                    img[mask] - mean
                ) / (std + 1e-8)

            return img

        flair_slice = normalize(flair_slice)
        t1ce_slice = normalize(t1ce_slice)

        # ---------------------------------------------------------
        # Stack FLAIR + T1ce
        # Shape: [2, H, W]
        # ---------------------------------------------------------
        image = np.stack(
            [flair_slice, t1ce_slice],
            axis=0
        ).astype(np.float32)

        # ---------------------------------------------------------
        # Whole Tumor mask
        #
        # BraTS labels:
        #   0 = background
        #   >0 = tumor
        #
        # Therefore:
        #   WT = label > 0
        # ---------------------------------------------------------
        mask = (
            seg_slice > 0
        ).astype(np.float32)

        mask = mask[np.newaxis, :, :]

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask)
        )