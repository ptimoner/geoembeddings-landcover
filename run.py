"""CLI entry point for the geo-embeddings land-cover Random Forest pipeline.

Examples
--------
  python run.py --region bern --embedding tessera
  python run.py --region all --embedding both
  python run.py --region bern --embedding alphaearth --cv spatial_block
"""
import argparse
import json
from pathlib import Path

from geoembeddings.config import RESULTS_ROOT
from geoembeddings.pipeline import REGIONS, run


def main():
    parser = argparse.ArgumentParser(description="Geo-embeddings land-cover Random Forest pipeline")
    parser.add_argument("--region", choices=list(REGIONS) + ["all"], default="all")
    parser.add_argument("--embedding", choices=["tessera", "alphaearth", "both"], default="both")
    parser.add_argument("--cv", choices=["random", "spatial_block"], default="spatial_block",
                         help="random = paper's published split; spatial_block = holds out whole "
                              "spatial tiles instead of individual points")
    parser.add_argument("--block-size-m", type=float, default=2000)
    parser.add_argument("--ncore", type=int, default=2)
    parser.add_argument("--no-predict", action="store_true",
                         help="skip the full-raster block prediction step (slow)")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT,
                         help="where to write results/<region>/<embedding>/... "
                              "(default: v2/results)")
    args = parser.parse_args()

    regions = list(REGIONS) if args.region == "all" else [args.region]
    embeddings = ["tessera", "alphaearth"] if args.embedding == "both" else [args.embedding]

    results = [
        run(
            region, embedding,
            cv_strategy=args.cv,
            ncore=args.ncore,
            block_size_m=args.block_size_m,
            predict=not args.no_predict,
            output_root=args.output_root,
        )
        for region in regions
        for embedding in embeddings
    ]

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
