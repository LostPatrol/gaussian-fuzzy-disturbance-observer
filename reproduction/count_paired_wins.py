"""Recompute Table II win counts from the supplied paired records."""

from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path


def main():
    """Report strict fit wins per generating bank and noise level."""
    record_path = Path(__file__).parent / "results" / "affine18_mc_pairs.csv"
    cells = defaultdict(dict)
    with record_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (row["bank"], Decimal(row["N"]))
            trial = int(row["rep"])
            if trial in cells[key]:
                raise ValueError(f"Duplicate trial {trial} in {key}")
            cells[key][trial] = Decimal(row["fit_error"]) < Decimal(row["local_error"])

    print("bank,noise,wins")
    for (bank, noise), trials in sorted(cells.items()):
        if set(trials) != set(range(1, 101)):
            raise ValueError(f"Expected trials 1 through 100 in {(bank, noise)}")
        print(f"{bank},{noise},{sum(trials.values())}")


if __name__ == "__main__":
    main()
