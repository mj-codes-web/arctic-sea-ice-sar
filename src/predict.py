import glob

import numpy as np
import torch

from .model import IcebergCNN


def load_ensemble(model_dir, device):
    paths = sorted(glob.glob(f"{model_dir}/cnn_fold*.pt"))
    assert paths, f"No fold models found in {model_dir}"
    models = []
    for p in paths:
        m = IcebergCNN().to(device)
        m.load_state_dict(torch.load(p, map_location=device))
        m.eval()
        models.append(m)
    return models


def normalize_chips(chips, inc, stats):
    """Apply the TRAINING normalisation to scene chips and incidence angles."""
    chips_n = ((chips - stats["mean"]) / stats["std"]).astype("float32")
    ang_n = ((inc - stats["a_mu"]) / stats["a_sd"]).astype("float32")
    return chips_n, ang_n


def predict_ensemble(models, chips_n, ang_n, T, device, bs=256):
    """Mean logit over all models x 4 rotations x 2 flips, temperature-scaled."""
    out = np.zeros(len(chips_n), dtype="float32")
    with torch.no_grad():
        for i in range(0, len(chips_n), bs):
            x = torch.from_numpy(chips_n[i:i + bs]).to(device)
            a = torch.from_numpy(ang_n[i:i + bs]).to(device)
            logits = []
            for m in models:
                for k in range(4):
                    xr = torch.rot90(x, k, dims=[2, 3])
                    for flip in (False, True):
                        logits.append(m(torch.flip(xr, [3]) if flip else xr, a))
            out[i:i + bs] = torch.sigmoid(torch.stack(logits).mean(0) / T).cpu().numpy()
    return out
