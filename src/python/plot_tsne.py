"""Plot the ablation t-SNE from a saved latent-vector NPZ file."""

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .visualization import plot_ablation_tsne, project_tsne
else:
    from visualization import plot_ablation_tsne, project_tsne


CONFIGS = {
    "MS-CAE": "c1_z",
    "MSLG-CAE": "c2_z",
    "MSLG-CAE + L_con + L_sparse": "c3_z",
}


def load_latents(path):
    with np.load(path, allow_pickle=False) as data:
        required = {"ids", "y", "split", "split_seed", "seed", *CONFIGS.values()}
        missing = required.difference(data.files)
        if missing:
            raise ValueError("Missing arrays: " + ", ".join(sorted(missing)))
        shared = {key: data[key] for key in ("ids", "y")}
        for key in ("split", "split_seed", "seed"):
            shared[key] = int(data[key].item())
        vectors = {name: data[key] for name, key in CONFIGS.items()}
    n = shared["ids"].size
    if (shared["ids"].shape != (n,) or shared["y"].shape != (n,)
            or any(z.ndim != 2 or len(z) != n for z in vectors.values())):
        raise ValueError("Latent vectors, sample IDs and labels must have matching lengths")
    return shared, vectors


def project_latents(shared, vectors):
    """Keep the same Test row order across the three independent projections."""
    xy = np.stack([project_tsne(vectors[name], shared["split_seed"]) for name in CONFIGS])
    return {**shared, "xy": xy}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example (from the repository root; replace RUN_FOLDER):\n  python src/python/plot_tsne.py docs/results/RUN_FOLDER/ablation_tsne_split1_seed986923.npz --output figures/tsne.png",
    )
    parser.add_argument("latent_file", type=Path, help="Saved ablation_tsne_*.npz")
    parser.add_argument("--output", type=Path, help="Save a PNG/PDF figure or export 2D coordinates as NPZ")
    parser.add_argument("--no-show", action="store_true", help="Do not open a window")
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        parser.exit(2)
    args = parser.parse_args()
    try:
        shared, vectors = load_latents(args.latent_file)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.output.suffix.lower() == ".npz":
                if args.output.resolve() == args.latent_file.resolve():
                    parser.error("Choose a separate output file for the projected coordinates")
                projected = project_latents(shared, vectors)
                with args.output.open("wb") as output:
                    np.savez_compressed(output, **projected)
                return
        ablation = {name: {**shared, "z": z} for name, z in vectors.items()}
        plot_ablation_tsne(
            ablation,
            output=args.output,
            show=not args.no_show,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
