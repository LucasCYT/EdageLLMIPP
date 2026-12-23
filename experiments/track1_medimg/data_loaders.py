"""Unified medical imaging dataset loaders for MedMNIST+ (224x224) and Brain Tumor MRI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DatasetBundle:
    """Standardized train/test PyTorch datasets and metadata for Track 1."""

    name: str
    task: str  # "binary" | "multiclass"
    num_classes: int
    train_dataset: Any
    test_dataset: Any
    primary_metric: str  # "auroc" | "macro_auroc"


def _build_transforms(input_size: int = 224, *, is_train: bool = False) -> Any:
    from torchvision import transforms  # type: ignore

    ops: list[Any] = [
        transforms.Lambda(lambda img: img.convert("RGB") if hasattr(img, "convert") else img),
        transforms.Resize((input_size, input_size)),
    ]
    if is_train:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class _MedMNISTLabelFixWrapper:
    """Normalizes MedMNIST 1-element array labels into plain int64 class indices."""

    def __init__(self, base_ds: Any) -> None:
        self._base = base_ds

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        img, target = self._base[idx]
        label = int(np.asarray(target).reshape(-1)[0])
        return img, label


class _HFImageDatasetWrapper:
    """Wraps a HuggingFace datasets split into a standard PyTorch (tensor, int_label) Dataset."""

    def __init__(
        self,
        hf_split: Any,
        transform: Any,
        image_col: str,
        label_col: str,
        label_map: dict[Any, int] | None = None,
    ) -> None:
        self._split = hf_split
        self._transform = transform
        self._image_col = image_col
        self._label_col = label_col
        self._label_map = label_map

    def __len__(self) -> int:
        return len(self._split)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        row = self._split[idx]
        img = row[self._image_col]
        if self._transform is not None:
            img = self._transform(img)
        raw_label = row[self._label_col]
        label = self._label_map[raw_label] if self._label_map is not None else int(raw_label)
        return img, label


def _maybe_subsample(dataset: Any, max_samples: int | None, seed: int) -> Any:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    from torch.utils.data import Subset  # type: ignore

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False).tolist()
    return Subset(dataset, indices)


def _load_medmnist_dataset(
    name: str,
    *,
    input_size: int,
    data_root: Path,
    seed: int,
    max_train_samples: int | None,
    max_eval_samples: int | None,
) -> DatasetBundle:
    import medmnist  # type: ignore

    data_root.mkdir(parents=True, exist_ok=True)
    if name == "pneumoniamnist":
        cls = medmnist.PneumoniaMNIST
        task, num_classes, metric = "binary", 2, "auroc"
    elif name == "pathmnist":
        cls = medmnist.PathMNIST
        task, num_classes, metric = "multiclass", 9, "macro_auroc"
    else:
        raise ValueError(f"Unsupported MedMNIST dataset: {name}")

    train_tf = _build_transforms(input_size, is_train=True)
    eval_tf = _build_transforms(input_size, is_train=False)

    train_raw = cls(split="train", transform=train_tf, download=True, size=input_size, root=str(data_root))
    test_raw = cls(split="test", transform=eval_tf, download=True, size=input_size, root=str(data_root))

    train_ds = _maybe_subsample(_MedMNISTLabelFixWrapper(train_raw), max_train_samples, seed)
    test_ds = _maybe_subsample(_MedMNISTLabelFixWrapper(test_raw), max_eval_samples, seed + 1)

    return DatasetBundle(
        name=name,
        task=task,
        num_classes=num_classes,
        train_dataset=train_ds,
        test_dataset=test_ds,
        primary_metric=metric,
    )


def _load_brain_tumor_mri(
    *,
    input_size: int,
    data_root: Path,
    hf_mirrors: list[str],
    seed: int,
    max_train_samples: int | None,
    max_eval_samples: int | None,
) -> DatasetBundle:
    train_tf = _build_transforms(input_size, is_train=True)
    eval_tf = _build_transforms(input_size, is_train=False)

    # Priority 1: Local ImageFolder directory (Training/ + Testing/ or train/ + test/)
    for train_dir_name, test_dir_name in (("Training", "Testing"), ("train", "test")):
        train_dir = data_root / train_dir_name
        test_dir = data_root / test_dir_name
        if train_dir.is_dir() and test_dir.is_dir():
            from torchvision.datasets import ImageFolder  # type: ignore

            train_full = ImageFolder(str(train_dir), transform=train_tf)
            test_full = ImageFolder(str(test_dir), transform=eval_tf)
            return DatasetBundle(
                name="brain_tumor_mri",
                task="multiclass",
                num_classes=len(train_full.classes),
                train_dataset=_maybe_subsample(train_full, max_train_samples, seed),
                test_dataset=_maybe_subsample(test_full, max_eval_samples, seed + 1),
                primary_metric="macro_auroc",
            )

    # Priority 2: Public HuggingFace mirror with automatic fallback
    from datasets import load_dataset  # type: ignore

    last_err: Exception | None = None
    ds_dict: Any = None
    for repo_id in hf_mirrors:
        # Prefer HuggingFace's auto-converted Parquet branch (~5s) over 7,000+ loose JPGs (~12m)
        for revision in ("refs/convert/parquet", None):
            try:
                ds_dict = (
                    load_dataset(repo_id, revision=revision)
                    if revision is not None
                    else load_dataset(repo_id)
                )
                break
            except (OSError, RuntimeError, ValueError) as exc:
                last_err = exc
                continue
        if ds_dict is not None:
            break

    if ds_dict is None:
        raise RuntimeError(
            f"Failed to load Brain Tumor MRI from local folder '{data_root}' or HF mirrors {hf_mirrors}."
        ) from last_err

    if "train" in ds_dict and "test" in ds_dict:
        hf_train, hf_test = ds_dict["train"], ds_dict["test"]
    else:
        only_split = next(iter(ds_dict.values()))
        split_res = only_split.train_test_split(test_size=0.2, seed=seed)
        hf_train, hf_test = split_res["train"], split_res["test"]

    cols = list(hf_train.column_names)
    image_col = next((c for c in ("image", "img", "pixel_values") if c in cols), cols[0])
    label_col = next((c for c in ("label", "labels", "class", "target") if c in cols), cols[-1])

    # Build deterministic label map if labels are string class names
    sample_label = hf_train[0][label_col]
    label_map: dict[Any, int] | None = None
    if isinstance(sample_label, str):
        unique_labels = sorted(set(hf_train[label_col]) | set(hf_test[label_col]))
        label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        num_classes = len(unique_labels)
    else:
        feat = hf_train.features.get(label_col)
        num_classes = int(getattr(feat, "num_classes", 4))

    train_ds = _maybe_subsample(
        _HFImageDatasetWrapper(hf_train, train_tf, image_col, label_col, label_map),
        max_train_samples,
        seed,
    )
    test_ds = _maybe_subsample(
        _HFImageDatasetWrapper(hf_test, eval_tf, image_col, label_col, label_map),
        max_eval_samples,
        seed + 1,
    )
    return DatasetBundle(
        name="brain_tumor_mri",
        task="multiclass",
        num_classes=num_classes,
        train_dataset=train_ds,
        test_dataset=test_ds,
        primary_metric="macro_auroc",
    )


def load_track1_dataset(
    dataset_name: str,
    config: dict[str, Any],
    *,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> DatasetBundle:
    """Dispatch loader for `pneumoniamnist`, `pathmnist`, or `brain_tumor_mri`."""
    norm = dataset_name.lower()
    ds_cfg = config.get("datasets", {})
    if norm in {"pneumoniamnist", "pathmnist"}:
        return _load_medmnist_dataset(
            norm,
            input_size=224,
            data_root=Path("datasets/medmnist_plus"),
            seed=seed,
            max_train_samples=max_train_samples,
            max_eval_samples=max_eval_samples,
        )
    if norm == "brain_tumor_mri":
        hr_cfg = ds_cfg.get("high_res_clinical", {})
        return _load_brain_tumor_mri(
            input_size=int(hr_cfg.get("input_size", 224)),
            data_root=Path(hr_cfg.get("data_root", "datasets/brain_tumor_mri")),
            hf_mirrors=list(
                hr_cfg.get(
                    "hf_mirrors",
                    [
                        "Simezu/brain-tumour-MRI-scan",
                        "sartajbhuvaji/Brain-Tumor-Classification",
                    ],
                )
            ),
            seed=seed,
            max_train_samples=max_train_samples,
            max_eval_samples=max_eval_samples,
        )
    raise ValueError(f"Unknown Track 1 dataset: {dataset_name}")


def sample_stratified_subset(dataset: Any, fraction_pct: float, seed: int) -> Any:
    """Extract a deterministic subset representing `fraction_pct`% of training data for recovery attacks."""
    from torch.utils.data import Subset  # type: ignore

    total = len(dataset)
    if total == 0:
        return dataset
    keep = max(1, round(total * (fraction_pct / 100.0)))
    keep = min(keep, total)
    rng = np.random.default_rng(seed)
    indices = rng.choice(total, size=keep, replace=False).tolist()
    return Subset(dataset, indices)
