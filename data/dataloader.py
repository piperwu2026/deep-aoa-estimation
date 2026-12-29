"""Make the data: random antenna snapshots and the correct answers.

Signal model (half-wavelength uniform linear array, single snapshot):

    y = sum_k a(theta_k) * s_k + v,
    a(theta) = [1, exp(-j*pi*sin(theta)), ..., exp(-j*pi*(M-1)*sin(theta))]^T

with complex Gaussian source signals of power gamma = 10^(SNR/10) and
unit-power complex Gaussian noise. Generation is vectorised: many
snapshots are made at once, so a fresh batch can be created at every
training step and the network never sees the same example twice.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

MAX_SOURCES = 4  # the model predicts 1..4 sources
SPECTRUM_GRID_DEG = np.arange(-35.0, 36.0)      # 71 angles, 1 degree apart


def steering_matrix(m_elems, doas_deg):
    """Antenna response for each angle.

    doas_deg has shape (batch, k). The result has shape (batch, m_elems, k).
    """
    antenna = np.arange(m_elems).reshape(1, -1, 1)
    angles_rad = np.deg2rad(doas_deg)[:, None, :]
    return np.exp(-1j * np.pi * antenna * np.sin(angles_rad))


def generate_snapshots(rng, n, k, m_elems, snr_db, fov, paper_amplitudes=False):
    """Make n snapshots, each with exactly k sources.

    snr_db: the SNR (in dB) of every snapshot, length n.
    Returns the snapshots (n, m_elems) and the sorted angles (n, k) in degrees.
    """
    doas = np.sort(rng.uniform(fov[0], fov[1], size=(n, k)), axis=1)
    power = 10.0 ** (np.asarray(snr_db, dtype=float) / 10.0)

    if paper_amplitudes:
        # Like the paper: size between 0.5 and 1.5, random phase.
        size = rng.uniform(0.5, 1.5, size=(n, k))
        phase = rng.uniform(0, 2 * np.pi, size=(n, k))
        signal = size * np.exp(1j * phase)
    else:
        # Default: random complex Gaussian source amplitudes.
        signal = (rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))) / np.sqrt(2)
    signal = signal * np.sqrt(power)[:, None]

    noise = (rng.standard_normal((n, m_elems)) + 1j * rng.standard_normal((n, m_elems))) / np.sqrt(2)
    a = steering_matrix(m_elems, doas)
    y = np.einsum("bmk,bk->bm", a, signal) + noise      # y = A * signal + noise
    return y, doas


def feature_dim(m_elems, spectrum=False):
    size = 2 * m_elems + 1
    if spectrum:
        size += len(SPECTRUM_GRID_DEG)
    return size


def beam_spectrum(y):
    """Beamformer spectrum: how much signal comes from each of the 71 angles.

    Every source shows up as a peak. (einsum is used instead of @ because
    of a NumPy/PyTorch library clash on Windows.)
    """
    m = y.shape[1]
    antenna = np.arange(m)[:, None]
    look = np.sin(np.deg2rad(SPECTRUM_GRID_DEG))[None, :]
    a = np.exp(-1j * np.pi * antenna * look)
    return np.abs(np.einsum("bm,mg->bg", y, a.conj())) / m


def snapshots_to_features(y, spectrum=False):
    """Turn complex snapshots into plain numbers for the network.

    1. Scale every snapshot so its average power is 1. (Between 0 dB and
       40 dB the size of the signal changes 100 times, and this makes
       training hard. The angles do not depend on the size.)
    2. Keep the removed power as one extra number, in log scale, so the
       network still knows how strong the signal was.
    3. Output: real parts, imaginary parts, log power (+ spectrum if asked).
    """
    power = np.mean(np.abs(y) ** 2, axis=1, keepdims=True)
    y = y / np.sqrt(power)
    log_power = (np.log10(power) - 2.0) / 2.0

    parts = [y.real, y.imag, log_power]
    if spectrum:
        parts.append(beam_spectrum(y))
    return np.concatenate(parts, axis=1).astype(np.float32)


def generate_batch(rng, batch_size, m_elems, snr_range, fov, k=None, spectrum=False,
                   paper_amplitudes=False):
    """Make one random batch.

    snr_range: (low, high) in dB, or one number for a fixed SNR.
    k:         a fixed number of sources, or None for a random mix of 1..4.

    Returns 4 numpy arrays:
        x       network input, shape (batch, 41)
        k_idx   number of sources minus 1 (the class label)
        angles  sorted angles divided by 25 (so between -1 and 1), padded with 0 to length 4
        snr     SNR in dB of every sample
    """
    if np.isscalar(snr_range):
        snr = np.full(batch_size, float(snr_range))
    else:
        snr = rng.uniform(snr_range[0], snr_range[1], size=batch_size)

    if k is None:
        n_sources = rng.integers(1, MAX_SOURCES + 1, size=batch_size)
    else:
        n_sources = np.full(batch_size, k)

    half_fov = max(abs(fov[0]), abs(fov[1]))
    x = np.zeros((batch_size, feature_dim(m_elems, spectrum)), dtype=np.float32)
    angles = np.zeros((batch_size, MAX_SOURCES), dtype=np.float32)

    # Make the samples with 1 source, then with 2 sources, and so on.
    for count in range(1, MAX_SOURCES + 1):
        rows = np.nonzero(n_sources == count)[0]
        if len(rows) == 0:
            continue
        y, doas = generate_snapshots(rng, len(rows), count, m_elems, snr[rows], fov, paper_amplitudes)
        x[rows] = snapshots_to_features(y, spectrum)
        angles[rows, :count] = doas / half_fov

    k_idx = (n_sources - 1).astype(np.int64)
    return x, k_idx, angles, snr.astype(np.float32)


def to_tensors(batch, device="cpu"):
    """Turn the 4 numpy arrays into PyTorch tensors."""
    return tuple(torch.from_numpy(part).to(device) for part in batch)


class SnapshotDataset(Dataset):
    """A fixed set of samples (used for validation and testing)."""

    def __init__(self, x, k_idx, angles, snr):
        self.x = x
        self.k_idx = k_idx
        self.angles = angles
        self.snr = snr

    def __len__(self):
        return len(self.k_idx)

    def __getitem__(self, i):
        return self.x[i], self.k_idx[i], self.angles[i], self.snr[i]

    @classmethod
    def generate(cls, n, m_elems, snr_range, fov, seed, k=None, spectrum=False, paper_amplitudes=False):
        """Make a new random dataset with n samples."""
        rng = np.random.default_rng(seed)
        batch = generate_batch(rng, n, m_elems, snr_range, fov, k, spectrum, paper_amplitudes)
        return cls(*to_tensors(batch))

