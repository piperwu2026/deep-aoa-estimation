# Results

- `figures/training_curves.png` — loss, angle RMSE, and source-count accuracy over
  60,000 training steps (final model, λ = 10).
- `figures/rmse_vs_snr.png` — angle RMSE vs SNR for 1–4 sources, sorted matching and
  the paper's closest-estimate metric.
- `figures/source_detection.png` — P(correct number of sources) vs SNR and the
  confusion matrix over all SNRs.
- `logs/` — the complete training log of every run in the README ablation table,
  including its exact config and final per-SNR results.
