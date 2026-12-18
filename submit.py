"""Stage a private Kaggle script and submit a time-limited job."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner", help="Your Kaggle username")
    parser.add_argument("--timeout", type=int, default=2700, help="Maximum runtime in seconds")
    parser.add_argument("--accelerator", choices=("cpu", "NvidiaTeslaT4"), default="cpu",
                        help="Run on CPU by default. Request a T4 explicitly when needed.")
    parser.add_argument("--dataset", action="append", default=[],
                        help="Kaggle dataset slug containing the original Cell-ACDC ZIP")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.owner):
        parser.error("Use the lowercase Kaggle username.")
    if args.timeout <= 0:
        parser.error("The timeout must be positive.")

    gpu = args.accelerator != "cpu"
    with tempfile.TemporaryDirectory(prefix="yeast-forecast-kaggle-") as staging:
        directory = Path(staging)
        shutil.copyfile(Path(__file__).with_name("forecast.py"), directory / "forecast.py")
        metadata = {
            "id": f"{args.owner}/yeast-division-forecast-poc",
            "title": "Yeast Division Forecast PoC",
            "code_file": "forecast.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": args.dataset,
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        command = ["kaggle", "kernels", "push", "--path", staging, "--timeout", str(args.timeout)]
        if gpu:
            command.extend(["--accelerator", args.accelerator])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
