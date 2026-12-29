"""Train BiME on the official LaboroTomato training split."""
import argparse
import gc
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="laboro_tomato directory containing train/ and annotations/train.json")
    parser.add_argument("--fold", type=int, choices=range(5), default=0, help="Held-out detector fold (default 0)")
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), help="Defaults to the first visible GPU if available")
    parser.add_argument("--stage", choices=("all", "yolo", "faster", "mask", "color"), default="all",
                        help="Train all components or a single stage in an existing fold directory")
    args = parser.parse_args()
    if not (args.dataset / "annotations/train.json").is_file() or not (args.dataset / "train").is_dir():
        parser.error("Pass the laboro_tomato directory containing train/ and annotations/train.json")

    import torch
    from bime.laboro import prepare
    from bime.detectors import train_region, train_yolo
    from bime.pipeline import fit_color

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    output = (args.output / f"fold{args.fold}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Keep images and labels isolated between folds and successive runs.
    with TemporaryDirectory(dir=output) as folder:
        data = Path(folder)
        train, held = prepare(args.dataset, data, args.fold)
        if not train or {r["part"] for r in held} != {0, 1, 2}:
            parser.error("A complete detector fold with three held-out color partitions is required")
        for stage in ("yolo", "faster", "mask", "color"):
            if args.stage not in ("all", stage):
                continue
            print(f"Fold {args.fold}: training {stage}", flush=True)
            if stage == "yolo":
                train_yolo(data / "tomato.yaml", output, device)
            elif stage == "color":
                fit_color(held, output, device, args.fold)
            else:
                train_region(train, output, stage, device)
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    print(f"Saved models to {output}")


if __name__ == "__main__":
    main()
