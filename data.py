"""Paired, subject-level 3-D MRI loading for AdaMM. Adapted from ACN."""
import hashlib
from pathlib import Path
import random

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def fingerprints(paths):
    return sorted(hashlib.sha256(Path(p).name.encode()).hexdigest() for p in paths)


def split_paths(config, split):
    if split not in ('train', 'val', 'test'):
        raise ValueError(split)
    root = Path(config['path_to_data']).expanduser()
    prefix = {'fets': 'FeTS', 'brats2018': 'Brats', 'brats': 'BraTS'}[config['dataset']]
    seen, resolved, result = set(), set(), {}
    for name in ('train', 'val', 'test'):
        folder = root / name
        cases = sorted(p for p in folder.iterdir() if p.is_dir()
                       and p.name.lower().startswith(prefix.lower())) if folder.is_dir() else []
        for case in cases:
            if case.name in seen or case.resolve() in resolved:
                raise ValueError('Overlapping subjects in train, val or test')
            seen.add(case.name)
            resolved.add(case.resolve())
        result[name] = [str(case) for case in cases]
    if not result[split]:
        raise ValueError(f"no {prefix} patient directories found in {root / split}")
    return result[split]


class Brats2018_divide(Dataset):
    def __init__(self, patients_dir, crop_size, modes, train=True, normalization=True,
                 dataset='brats', rotate=True):
        self.patients_dir = patients_dir
        self.modes = modes
        self.train = train
        self.crop_size = tuple(map(int, crop_size))
        self.normalization = normalization
        self.dataset = dataset
        self.rotate = rotate

    def __len__(self):
        return len(self.patients_dir)

    def __getitem__(self, index):
        folder = Path(self.patients_dir[index])
        separator = '-' if self.dataset == 'brats' else '_'
        volumes = []
        reference = None
        for mode in [*self.modes, 'seg']:
            image = nib.load(folder / f"{folder.name}{separator}{mode}.nii.gz")
            if len(image.shape) != 3 or not np.allclose(image.header.get_zooms(), 1.0, atol=1e-3):
                raise ValueError("Expected aligned 3D images pre-resampled to 1 mm isotropic spacing")
            if reference is None:
                reference = image
            if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4):
                raise ValueError("Image and label grids do not match")
            volume = image.get_fdata(dtype=np.float32)
            if not np.isfinite(volume).all():
                raise ValueError("Non-finite input volume")
            volumes.append(volume)
        seg = volumes.pop()
        et = 3 if self.dataset == 'brats' else 4
        labels = (0, 1, 2, 3, 4) if et == 3 else (0, 1, 2, 4)
        if not np.isin(seg, labels).all():
            raise ValueError("Unexpected segmentation labels for the selected dataset")
        x, y = self.aug_sample(volumes, seg)
        if self.normalization:
            x = np.stack([self.normlize(v) for v in x])
        tissue = np.concatenate([y == 1, y == 2, y == et])
        cls = tissue.reshape(3, -1).any(axis=1)
        target = self.channels(tissue)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                torch.from_numpy(target.astype(np.float32)), torch.from_numpy(cls.astype(np.float32)))

    @staticmethod
    def channels(tissue):
        return np.concatenate([tissue, ~tissue.any(axis=0, keepdims=True)])

    @staticmethod
    def normlize(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    def _crop(self, x, y, training):
        if x.shape[1:] != y.shape[1:]:
            raise ValueError("MRI and label volumes must be aligned")
        padding = [(0, 0)]
        slices = [slice(None)]
        for n, size in zip(x.shape[1:], self.crop_size):
            gap = max(0, size - n)
            padding.append((gap // 2, gap - gap // 2))
            span = max(0, n - size)
            start = random.randint(0, span) if training else span // 2
            slices.append(slice(start, start + size))
        def apply(array):
            if any(lo or hi for lo, hi in padding):
                array = np.pad(array, padding)
            return array[tuple(slices)]
        return apply(x), apply(y)

    def random_crop(self, x, y):
        return self._crop(x, y, True)

    def center_crop(self, x, y):
        return self._crop(x, y, False)

    def aug_sample(self, volumes, mask):
        x, y = self._crop(np.stack(volumes), mask[None], self.train)
        if self.train:
            for axis in (1, 2, 3):
                if random.random() < 0.5:
                    x, y = np.flip(x, axis), np.flip(y, axis)
            if self.rotate:
                # Rotate in-plane without interpolating tissue labels or swapping axis sizes.
                k = random.choice([0, 1, 2, 3] if x.shape[1] == x.shape[2] else [0, 2])
                x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
        return x, y


class Brats2018(Brats2018_divide):
    """Legacy region channels, distinct from the three independent tissue targets."""
    @staticmethod
    def channels(tissue):
        return np.stack([tissue.any(0), tissue[0] | tissue[2], tissue[2], ~tissue.any(0)])

    def __getitem__(self, index):
        x, y, _ = super().__getitem__(index)
        return x, y, y[:3].flatten(1).amax(1)


def make_loader(config, split, batch_size, workers, pin_memory, cls=Brats2018_divide):
    training = split == 'train'
    dataset = cls(split_paths(config, split), config['inputshape'], config['modalities'],
                  train=training, dataset=config['dataset'], rotate=config.get('rotate', True))
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                      pin_memory=pin_memory, shuffle=training)


def make_data_loaders_divide(config, cls=Brats2018_divide):
    workers = int(config.get('workers', 0))
    pin = torch.cuda.is_available()
    return {'train': make_loader(config, 'train', int(config['batch_size_tr']), workers, pin, cls),
            'eval': make_loader(config, 'val', int(config['batch_size_va']), workers, pin, cls)}


def make_data_loaders(config):
    return make_data_loaders_divide(config, Brats2018)
