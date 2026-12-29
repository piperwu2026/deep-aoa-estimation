# Checkpoints

Trained model files (`*.pt`, ~13 MB each) are not stored in git. Retrain any of them
with the commands in the main README, or place a checkpoint here as `model.pt` to enable
the final-model quality test.

| Checkpoint | Configuration | Training log |
|---|---|---|
| `model.pt` (final) | λ = 10, sorted loss | `results/logs/train_log.txt` |
| `model_w5.pt` | λ = 5 | `results/logs/train_log_w5.txt` |
| `model_w50.pt` | λ = 50 | `results/logs/train_log_w50.txt` |
| `model_modified.pt` | spectrum features + separate classifier, λ = 50 | `results/logs/train_log_modified.txt` |
| `model_residual.pt` | residual connections, λ = 10 | `results/logs/train_log_residual.txt` |
| `model_paperdata.pt` | paper-style source amplitudes, λ = 10 | `results/logs/train_log_paperdata.txt` |
| `model_closest.pt` | closest-estimate loss, λ = 10 | `results/logs/train_log_closest.txt` |

Each checkpoint file contains the model weights, the full experiment config, the
training history, and the evaluation results (`training/utils.py: save_checkpoint`).
