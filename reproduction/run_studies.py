"""Run all four manuscript studies and draw the figures from their saved records."""

from argparse import ArgumentParser
from pathlib import Path

from channel import ROOT
from geometry import collision_study, count_study
from recovery import mismatch_study, noise_study
from sharp_affine import sharp_study
from affine17_example import example_study
from affine_recovery import run as affine_run
from affine_plots import draw_affine


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--figures", type=Path, default=ROOT.parent/"source"/"figures")
    parser.add_argument("--workers", type=int, default=1, help="E3(b) worker processes")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for study in (count_study, collision_study, sharp_study, example_study,
                  noise_study, mismatch_study):
        study(args.output)
        print(study.__name__, "complete", flush=True)
    affine_run(args.output, args.workers)
    from plots import draw
    draw(args.output, args.figures)
    draw_affine(args.output, args.figures)
