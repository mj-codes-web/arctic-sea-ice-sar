import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


def load_train(path):
    df = pd.read_json(path)
    df["inc_angle"] = pd.to_numeric(df["inc_angle"], errors="coerce")
    return df


def make_arrays(df):
    """Build (N, 3, 75, 75) float32 chips: HH, HV, HH-HV in dB."""
    hh = np.stack(df["band_1"].apply(lambda x: np.array(x).reshape(75, 75)))
    hv = np.stack(df["band_2"].apply(lambda x: np.array(x).reshape(75, 75)))
    X = np.stack([hh, hv, hh - hv], axis=1).astype("float32")
    y = df["is_iceberg"].values.astype("float32")
    angle = df["inc_angle"].values.astype("float32")
    return X, y, angle


def split_and_normalize(X, y, angle, test_size=0.2, seed=42):
    """Stratified split; all statistics come from the TRAIN part only."""
    idx_tr, idx_va = train_test_split(np.arange(len(y)), test_size=test_size,
                                      stratify=y, random_state=seed)
    mean = X[idx_tr].mean(axis=(0, 2, 3), keepdims=True)
    std = X[idx_tr].std(axis=(0, 2, 3), keepdims=True)
    X = ((X - mean) / std).astype("float32")

    med = float(np.nanmedian(angle[idx_tr]))
    angle = np.where(np.isnan(angle), med, angle)
    a_mu, a_sd = float(angle[idx_tr].mean()), float(angle[idx_tr].std())
    angle = ((angle - a_mu) / a_sd).astype("float32")

    stats = dict(mean=mean, std=std, med=med, a_mu=a_mu, a_sd=a_sd)
    return X, angle, idx_tr, idx_va, stats


class IcebergDS(Dataset):
    def __init__(self, X, angle, y, idx, augment=False):
        self.X, self.angle, self.y, self.idx, self.augment = X, angle, y, idx, augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = torch.from_numpy(self.X[j])
        if self.augment:
            if torch.rand(1) < 0.5:
                x = torch.flip(x, [2])
            if torch.rand(1) < 0.5:
                x = torch.flip(x, [1])
            x = torch.rot90(x, k=int(torch.randint(0, 4, (1,))), dims=[1, 2])
        return x, torch.tensor(self.angle[j]), torch.tensor(self.y[j])
