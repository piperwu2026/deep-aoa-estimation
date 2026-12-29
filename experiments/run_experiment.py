"""Train the network, test it and save it.

Run from the project folder, for example:
    python experiments/run_experiment.py --steps 60000 --eval-every 1000 --angle-weight 10
"""
import argparse
import os
import sys

# let Python find the folders data/, models/ and training/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from training.trainer import train
from training.utils import Config, evaluate, save_checkpoint


def main():
    # 1. read the options from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=Config.steps)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--eval-every", type=int, default=Config.eval_every)
    parser.add_argument("--angle-weight", type=float, default=Config.angle_weight,
                        help="lambda in: loss = CE + lambda * angle MSE")
    parser.add_argument("--spectrum", action="store_true", help="add the beamformer spectrum to the input")
    parser.add_argument("--separate-classifier", action="store_true", help="own layers for counting sources")
    parser.add_argument("--residual", action="store_true", help="shortcuts between the layers")
    parser.add_argument("--paper-amplitudes", action="store_true", help="source sizes like in the paper")
    parser.add_argument("--closest-loss", action="store_true", help="the paper's closest-guess angle loss")
    parser.add_argument("--out", default="checkpoints/model.pt", help="where to save the model")
    args = parser.parse_args()

    if args.closest_loss:
        loss_type = "closest"
    else:
        loss_type = "sorted"

    if torch.cuda.is_available():
        device = "cuda"      # GPU
    else:
        device = "cpu"

    cfg = Config(steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                 eval_every=args.eval_every, angle_weight=args.angle_weight,
                 spectrum_features=args.spectrum, separate_classifier=args.separate_classifier,
                 residual=args.residual, paper_amplitudes=args.paper_amplitudes,
                 loss_type=loss_type, device=device)
    print(cfg)

    # 2. train
    model, history = train(cfg, log=lambda text: print(text, flush=True))

    # 3. test
    results = evaluate(model, cfg)

    # 4. save
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_checkpoint(args.out, model, cfg, history, results)
    print("saved", args.out)

    # 5. print the results
    print("SNR [dB]      :", results["snrs"])
    for k in range(1, 5):
        print(f"RMSE k={k} [deg]:", [round(v, 2) for v in results["rmse_sorted"][k]])
    print("P(correct k)  :", [round(v, 3) for v in results["accuracy"]])


if __name__ == "__main__":
    main()
