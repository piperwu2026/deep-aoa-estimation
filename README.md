# Deep Angle-of-Arrival Estimation from a Single Snapshot

Shiyu Wu · MSc student in Signal Processing and Data Science, Aalto University

From **one snapshot** of a 20-element half-wavelength uniform linear array, a deep MLP
estimates **how many sources are present (1–4)** and **the angle of arrival of each**,
inside a ±25° field of view. The architecture follows Bialer, Garnett & Tirer,
*Performance Advantages of Deep Neural Networks for Angle of Arrival Estimation*
(ICASSP 2019); the data pipeline, training setup, and the ablation study below are mine.

![Angle RMSE and source-count accuracy vs SNR](results/figures/rmse_vs_snr.png)

## Headline results

Final model (λ = 10, see below), tested on 5,000 fresh snapshots per SNR and per source
count, SNR uniform over the training range 0–40 dB:

| SNR | P(correct number of sources) | Angle RMSE, 1 source | Angle RMSE, 4 sources |
|---|---|---|---|
| 0 dB | 0.508 | 6.49° | 5.82° |
| 20 dB | 0.846 | 0.76° | 2.71° |
| 40 dB | **0.884** | **0.12°** | 2.44° (1.10° with the paper's closest-estimate metric) |

Full curves: [`results/figures/`](results/figures/) · training logs for every run:
[`results/logs/`](results/logs/) · full analysis: [`notebooks/report.ipynb`](notebooks/report.ipynb)

## Method

- **Signal model.** `y = Σₖ a(θₖ)sₖ + v` with steering vector
  `a(θ) = [1, e^(−jπ sinθ), …, e^(−jπ(M−1)sinθ)]ᵀ`, M = 20, complex Gaussian source
  amplitudes with power `γ = 10^(SNR/10)`, unit-power complex Gaussian noise.
- **Features (41 inputs).** Real and imaginary parts of the snapshot, power-normalised
  (raw amplitude varies 100× over 0–40 dB), plus the removed log-power as one extra
  input so the network still knows how noisy the snapshot is.
- **Network.** 8 fully connected layers (64, 64, 128, 256, 512, 1024, 2048, 256) with
  batch normalisation and ReLU — 3,341,134 parameters — then five heads: 4 logits for
  the source count and four regression heads (1, 2, 3, 4 outputs) for the angles.
- **Loss.** `L = CE(source count) + λ · MSE(angles)`, training only the angle head of
  the true source count, as in the paper. Angles are sorted before the MSE (the paper
  uses a closest-estimate loss; both are implemented and compared below).
- **Training.** No fixed dataset: a vectorised generator creates a fresh random batch
  (random source count, angles, SNR ∈ [0, 40] dB) at every step, so the network never
  sees the same example twice. 60,000 steps × batch 1024 ≈ 61.4M simulated snapshots,
  AdamW with warm-up + cosine decay, ~22 min on a GTX 1650.

![Training curves](results/figures/training_curves.png)

## What I changed and tested (ablations)

Every variant was trained for the same 60,000 steps and evaluated on the same test data.
Negative results are reported as-is.

| Experiment | Result |
|---|---|
| **Loss weight λ: 50 → 10** | P(correct K) at 40 dB **0.845 → 0.884**; 4-source RMSE 2.65° → 2.44°. The shared trunk was over-weighted towards angles. λ = 5 ties λ = 10 (0.885), so λ = 10 is the final model. |
| Beamformer-spectrum features + separate classifier trunk (6.69M params) | Worse: 0.805 at 40 dB, 4-source RMSE 3.35°, 2× training time. Rejected. |
| Residual connections (6.66M params) | No gain: 0.882 at 40 dB, slightly worse angle RMSE. Rejected. |
| Paper-style source amplitudes (uniform [0.5, 1.5] instead of Gaussian) | Diagnostic: accuracy rises to 0.921 at 40 dB and 4-source RMSE matches the paper at 10 dB — most of the gap to the paper comes from the harder Gaussian amplitude model (a source can be arbitrarily weak in one snapshot), not from the network. |
| Paper's closest-estimate loss (eq. 3) instead of sorted MSE | Source detection unchanged (0.883); better under the paper's own metric (4-source RMSE 0.90° vs 1.10°) but much worse under sorted matching (4.39° vs 2.44°), because outputs may collapse onto one source. Sorted loss kept. |

![Source-count accuracy and confusion matrix](results/figures/source_detection.png)

## Reproduce

```bash
pip install -r requirements.txt

# unit tests (data model, network, loss, short training run; ~1 min on CPU)
python -m unittest -v tests.test_project

# retrain the final model (GPU used automatically if available)
python experiments/run_experiment.py --steps 60000 --angle-weight 10 --out checkpoints/model.pt

# variants from the ablation table
python experiments/run_experiment.py --steps 60000 --angle-weight 50 --out checkpoints/model_w50.pt
python experiments/run_experiment.py --steps 60000 --spectrum --separate-classifier --angle-weight 50 --out checkpoints/model_modified.pt
python experiments/run_experiment.py --steps 60000 --residual --out checkpoints/model_residual.pt
python experiments/run_experiment.py --steps 60000 --paper-amplitudes --out checkpoints/model_paperdata.pt
python experiments/run_experiment.py --steps 60000 --closest-loss --out checkpoints/model_closest.pt
```

Trained checkpoints (13 MB each) are not stored in git; `checkpoints/README.md` lists
them and the log each one produced. With `checkpoints/model.pt` present, the test suite
additionally verifies the final model's reported quality (accuracy > 0.85 and
1-source RMSE < 0.5° at 40 dB).

## Project structure

```
data/dataloader.py            vectorised snapshot generator, features, Dataset
models/network.py             the MLP (AoANet), incl. residual / separate-classifier variants
training/utils.py             config, loss (sorted + closest), metrics, checkpoints
training/trainer.py           training loop (fresh batch every step)
experiments/run_experiment.py train + evaluate + save, all ablations as flags
tests/test_project.py         unit tests
notebooks/report.ipynb        full report: method, results, ablation analysis
results/figures/              result plots
results/logs/                 training log of every run in the ablation table
```

## Limitations

- Simulated data only: ideal half-wavelength ULA, no array calibration errors, mutual
  coupling, or correlated sources; a single snapshot (no covariance averaging).
- Sources closer than a few degrees are frequently merged into one (see the confusion
  matrix) — this is the main source-count error at high SNR.
- Angle RMSE is reported with the true source count known, as in the paper; end-to-end
  error when the count is also estimated is higher.

## Attribution and AI use

Developed as an Aalto University course project (Machine Learning for Signal
Processing), implementing and extending the approach of:

> O. Bialer, N. Garnett, and T. Tirer, "Performance Advantages of Deep Neural Networks
> for Angle of Arrival Estimation," *Proc. ICASSP 2019*, pp. 3907–3911.
> [arXiv:1902.03569](https://arxiv.org/abs/1902.03569)

The architecture and the closest-estimate loss/metric are from that paper; the
20-antenna setup, power-normalised features, sorted-angle loss, on-the-fly training
data, and all experiments are my own work. Course-provided material is not included in
this repository. As disclosed in the course report, AI assistance was used for parts of
the code implementation (approx. 66% of the code, from my pseudocode and structure,
with design and experiment decisions mine); I can explain and defend every part of it.

## License

MIT — see [LICENSE](LICENSE). The license covers my code in this repository, not the
paper it is based on.
