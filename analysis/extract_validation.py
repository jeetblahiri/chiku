"""Export the periodic held-out validation losses used in Supplement S5."""
import argparse
import csv
import json
from pathlib import Path
import sys


def records(folder):
    inventory = Path(__file__).resolve().parent / "inputs" / "runs.csv"
    with inventory.open() as fh:
        runs = sorted(csv.DictReader(fh), key=lambda row: row["run"])
    for row in runs:
        # Distillation logs report a batch loss in the validation field.
        if not int(row["steps"]) or row["loss"] == "distill":
            continue
        key = row["run"]
        run = folder / key
        cfg = json.loads((run / "summary.json").read_text())["cfg"]
        micro, accum = cfg["micro_batch_eff"], cfg["grad_accum"]
        windows = cfg["val_batches"] * micro * accum
        with (run / "log.jsonl").open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if "val_loss" not in event:
                    continue
                updates = event["step"] + 1
                assert event["samples"] == updates * micro * accum
                yield key, updates, event["val_loss"], micro, accum, windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Original runs_v2 directory")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["run", "updates", "val_loss", "microbatch", "grad_accum", "validation_windows"])
    writer.writerows(records(parser.parse_args().folder))
