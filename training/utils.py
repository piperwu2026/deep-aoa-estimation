
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from data.dataloader import generate_batch, to_tensors, feature_dim, MAX_SOURCES
from models.network import AoANet, select_head, PAPER_WIDTHS


@dataclass
class Config:
    """All settings of one experiment."""
    # antennas and scene
    m_elems: int = 20                     # antennas (paper uses 16)
    fov: tuple = (-25.0, 25.0)            
    snr_range: tuple = (0.0, 40.0)        
    hidden: tuple = PAPER_WIDTHS          
    spectrum_features: bool = False      
    loss_type: str = "sorted"            
    paper_amplitudes: bool = False       
    residual: bool = False                
    separate_classifier: bool = False    

    # training
    batch_size: int = 1024                # samples per step
    steps: int = 4000                     # number of training steps
    lr: float = 2e-3                      # learning rate
    weight_decay: float = 1e-4
    warmup_steps: int = 200               
    angle_weight: float = 50.0            # lambda in: loss = CE + lambda * MSE
    eval_every: int = 200                
    val_size: int = 20000                 
    seed: int = 73                       
    device: str = "cpu"                   
    trained_on: str = ""                 

    @property
    def half_fov(self):
        return max(abs(self.fov[0]), abs(self.fov[1]))


def build_model(cfg):
    """Make a new network that matches the settings."""
    extra = feature_dim(cfg.m_elems, cfg.spectrum_features) - 2 * cfg.m_elems
    model = AoANet(m_elems=cfg.m_elems, hidden=cfg.hidden, extra_inputs=extra,
                   separate_classifier=cfg.separate_classifier, residual=cfg.residual)
    return model.to(cfg.device)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def source_mask(k_idx):
    """1 for angles that exist, 0 for padding. Shape (batch, 4).

    Example: 2 sources (k_idx = 1) gives [1, 1, 0, 0].
    """
    positions = torch.arange(MAX_SOURCES, device=k_idx.device)
    return (positions[None, :] <= k_idx[:, None]).float()


def compute_loss(logits, angles, k_idx, target, angle_weight, loss_type="sorted"):
    """loss = cross entropy (number of sources) + angle_weight * MSE (angles).

    Like in the paper, only the angle head of the TRUE number of sources
    is trained for each sample.
    """
    ce = F.cross_entropy(logits, k_idx)
    pred = select_head(angles, k_idx)
    mask = source_mask(k_idx)
    n_real = mask.sum(dim=1)            

    if loss_type == "closest":
        # Same in paper's eq. (3): compare every true angle with the closest guess.
        dist = (pred[:, :, None] - target[:, None, :]) ** 2      # (batch, guess, true)
        dist = dist.masked_fill(mask[:, :, None] == 0, 1e4)     # ignore padded guesses
        closest = dist.min(dim=1).values                         # (batch, true)
        mse = ((closest * mask).sum(dim=1) / n_real).mean()
    else:
        # Sorted
        error = (pred - target) ** 2 * mask
        mse = (error.sum(dim=1) / n_real).mean()

    return ce + angle_weight * mse, ce, mse


def squared_errors_sorted(pred_deg, true_deg, k):
    """Error of each sample: sort the guesses, then compare in order."""
    pred_sorted = torch.sort(pred_deg[:, :k], dim=1).values
    return ((pred_sorted - true_deg[:, :k]) ** 2).mean(dim=1)


def squared_errors_closest(pred_deg, true_deg, k):
    """Error of each sample as in eq. (3) of the paper:
    every true angle is compared with the closest guess."""
    dist = (pred_deg[:, :k, None] - true_deg[:, None, :k]) ** 2   # (batch, guess, true)
    return dist.min(dim=1).values.mean(dim=1)


@torch.no_grad()
def evaluate(model, cfg, snrs=range(0, 41, 5), n_per_point=5000, seed=12345):
    """Test the model on new data, for every SNR and every number of sources.

    Returns a dictionary:
      rmse_sorted[k], rmse_closest[k]: angle RMSE in degrees for k sources,
          when k is known (like Fig. 3 of the paper)
      accuracy:        how often the number of sources is correct (Fig. 7)
      accuracy_per_k:  the same, separately for each true k
      confusion:       4x4 table, row = true k, column = guessed k
    """
    model.eval()
    rng = np.random.default_rng(seed)
    snrs = list(snrs)
    ks = range(1, MAX_SOURCES + 1)
    out = {"snrs": snrs,
           "rmse_sorted": {k: [] for k in ks},
           "rmse_closest": {k: [] for k in ks},
           "accuracy_per_k": {k: [] for k in ks},
           "accuracy": []}
    confusion = np.zeros((MAX_SOURCES, MAX_SOURCES), dtype=np.int64)

    for snr in snrs:
        correct = 0
        for k in ks:
            batch = generate_batch(rng, n_per_point, cfg.m_elems, float(snr), cfg.fov, k=k,
                                   spectrum=cfg.spectrum_features,
                                   paper_amplitudes=cfg.paper_amplitudes)
            x, k_idx, target, _ = to_tensors(batch, cfg.device)
            logits, angles = model(x)

            # angle error (we use the head of the TRUE number of sources)
            pred_deg = select_head(angles, k_idx) * cfg.half_fov
            true_deg = target * cfg.half_fov
            rmse_sorted = squared_errors_sorted(pred_deg, true_deg, k).mean().sqrt().item()
            rmse_closest = squared_errors_closest(pred_deg, true_deg, k).mean().sqrt().item()
            out["rmse_sorted"][k].append(rmse_sorted)
            out["rmse_closest"][k].append(rmse_closest)

            # number of sources
            k_hat = logits.argmax(dim=1)
            hits = (k_hat == k_idx).sum().item()
            correct += hits
            out["accuracy_per_k"][k].append(hits / n_per_point)
            confusion[k - 1] += np.bincount(k_hat.cpu().numpy(), minlength=MAX_SOURCES)

        out["accuracy"].append(correct / (MAX_SOURCES * n_per_point))

    out["confusion"] = confusion.tolist()
    return out


def save_checkpoint(path, model, cfg, history=None, results=None):
    """Save weights, settings, learning curve and test results in one file."""
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                "history": history, "results": results}, path)


def load_checkpoint(path, device="cpu"):
    """Load a saved model. Returns (model, cfg, history, results)."""
    saved = torch.load(path, map_location=device, weights_only=False)
    settings = saved["config"]
    settings["fov"] = tuple(settings["fov"])
    settings["snr_range"] = tuple(settings["snr_range"])
    settings["hidden"] = tuple(settings["hidden"])
    trained_on = settings.pop("trained_on", "") or settings["device"]

    cfg = Config(**settings)
    cfg.trained_on = trained_on       # where it was trained (e.g. "cuda")
    cfg.device = device               # where it runs now

    model = build_model(cfg)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, cfg, saved.get("history"), saved.get("results")
