"""Train PushT Diffusion Policy with six native commands from audited bundles."""

import argparse
from pathlib import Path

from scripts.train_peg_diffusion import train_push_t

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    train_push_t(args.bundles, args.out, steps=args.steps, seed=args.seed)
