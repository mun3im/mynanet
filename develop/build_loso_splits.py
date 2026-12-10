#!/usr/bin/env python3
"""
Build 5-fold leave-one-source-out (LOSO) split CSVs for MynaNet training
scripts (1j_hardsigmoid_5x5dw.py, 1o_fcn_epilogue.py, etc.).

Matches the protocol described in mynanet_acm_tecs.tex Sec. "Source-disjoint
robustness (leave-one-source-out)": the 7,200 clips derive from ~1,381
distinct Xeno-canto source recordings. Sources are partitioned into 5 strata,
balanced per species, so no clip from a held-out recording is ever seen in
training and every clip is tested exactly once across the 5 folds.

For each fold k: the held-out stratum becomes `test`; a small slice of each
of the remaining 4 strata becomes `val` (for early stopping / LR scheduling,
which the training scripts require); everything else is `train`. Val sources
are drawn only from the 4 non-held-out strata, so the held-out stratum is
used exclusively as test data, consistent with the paper's description.

Output: one CSV per fold, `loso_fold{k}.csv`, with a header comment the
training scripts already parse (see 1j_hardsigmoid_5x5dw.py line ~347):
    # loso k=5 fold=<k> seed=<seed>
    file_id,split

Usage:
    python3 build_loso_splits.py \\
        --clips_csv /path/to/metadata16khz/clips.csv \\
        --qc_csv /path/to/metadata16khz/qc_report.csv \\
        --k 5 --seed 42 --val_frac 0.1 \\
        --out_dir /path/to/metadata16khz/loso_splits
"""

import argparse
import csv
import os
import random
from collections import defaultdict


def load_source_to_species(clips_csv, qc_csv):
    """Join clips.csv (file_id -> source_id) with qc_report.csv (file -> species)."""
    file_to_source = {}
    with open(clips_csv, newline="") as f:
        for row in csv.DictReader(f):
            file_to_source[row["file_id"].upper()] = row["source_id"]

    file_to_species = {}
    with open(qc_csv, newline="") as f:
        for row in csv.DictReader(f):
            fname = row["file"].rsplit(".", 1)[0]
            file_to_species[fname.upper()] = row["species"]

    source_to_species = {}
    source_to_files = defaultdict(list)
    missing = 0
    for file_id, source_id in file_to_source.items():
        species = file_to_species.get(file_id)
        if species is None:
            missing += 1
            continue
        source_to_species[source_id] = species
        source_to_files[source_id].append(file_id)

    if missing:
        print(f"  warning: {missing} clips.csv rows had no qc_report.csv match (skipped)")

    return source_to_species, source_to_files


def stratify_sources_into_k_folds(source_to_species, k, seed):
    """Partition sources into k strata, balanced per species (round-robin
    after a per-species shuffle), so each fold holds out ~1/k of every
    species' sources."""
    rng = random.Random(seed)

    species_to_sources = defaultdict(list)
    for source_id, species in source_to_species.items():
        species_to_sources[species].append(source_id)

    fold_of_source = {}
    for species, sources in species_to_sources.items():
        sources = sorted(sources)  # deterministic order before shuffling
        rng.shuffle(sources)
        for i, source_id in enumerate(sources):
            fold_of_source[source_id] = i % k

    return fold_of_source


def write_fold_csv(out_path, k, fold, seed, file_id_to_split):
    with open(out_path, "w", newline="") as f:
        f.write(f"# loso k={k} fold={fold} seed={seed}\n")
        writer = csv.writer(f)
        writer.writerow(["file_id", "split"])
        for file_id, split in sorted(file_id_to_split.items()):
            writer.writerow([file_id, split])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips_csv", required=True, help="path to clips.csv (file_id, source_id, ...)")
    p.add_argument("--qc_csv", required=True, help="path to qc_report.csv (file, species, ...)")
    p.add_argument("--k", type=int, default=5, help="number of LOSO folds (default: 5)")
    p.add_argument("--seed", type=int, default=42, help="seed for source-to-fold shuffle and val carve-out")
    p.add_argument("--val_frac", type=float, default=0.1,
                    help="fraction of each non-held-out stratum's sources to carve into val (default: 0.1)")
    p.add_argument("--out_dir", required=True, help="output directory for loso_fold{k}.csv files")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading source/species mapping from {args.clips_csv} + {args.qc_csv} ...")
    source_to_species, source_to_files = load_source_to_species(args.clips_csv, args.qc_csv)
    print(f"  {len(source_to_species)} distinct sources, "
          f"{sum(len(v) for v in source_to_files.values())} clips")

    fold_of_source = stratify_sources_into_k_folds(source_to_species, args.k, args.seed)

    rng = random.Random(args.seed)

    for fold in range(args.k):
        test_sources = {s for s, f in fold_of_source.items() if f == fold}
        trainval_sources = [s for s, f in fold_of_source.items() if f != fold]

        # Carve a val slice out of the trainval sources, stratified per species,
        # never touching the held-out (test) stratum.
        species_to_trainval = defaultdict(list)
        for source_id in trainval_sources:
            species_to_trainval[source_to_species[source_id]].append(source_id)

        val_sources = set()
        for species, sources in species_to_trainval.items():
            sources = sorted(sources)
            rng.shuffle(sources)
            n_val = max(1, round(len(sources) * args.val_frac))
            val_sources.update(sources[:n_val])

        train_sources = set(trainval_sources) - val_sources

        file_id_to_split = {}
        for source_id in test_sources:
            for file_id in source_to_files[source_id]:
                file_id_to_split[file_id] = "test"
        for source_id in val_sources:
            for file_id in source_to_files[source_id]:
                file_id_to_split[file_id] = "val"
        for source_id in train_sources:
            for file_id in source_to_files[source_id]:
                file_id_to_split[file_id] = "train"

        out_path = os.path.join(args.out_dir, f"loso_fold{fold}.csv")
        write_fold_csv(out_path, args.k, fold, args.seed, file_id_to_split)

        n_train = sum(1 for v in file_id_to_split.values() if v == "train")
        n_val = sum(1 for v in file_id_to_split.values() if v == "val")
        n_test = sum(1 for v in file_id_to_split.values() if v == "test")
        print(f"  fold {fold}: {len(test_sources)} test sources, "
              f"{n_train} train / {n_val} val / {n_test} test clips -> {out_path}")

    # Sanity check: every clip tested exactly once across all folds
    all_test_files = set()
    overlap = 0
    for fold in range(args.k):
        test_sources = {s for s, f in fold_of_source.items() if f == fold}
        for source_id in test_sources:
            for file_id in source_to_files[source_id]:
                if file_id in all_test_files:
                    overlap += 1
                all_test_files.add(file_id)

    total_clips = sum(len(v) for v in source_to_files.values())
    print(f"\nSanity check: {len(all_test_files)}/{total_clips} clips appear as test "
          f"exactly once across all {args.k} folds ({overlap} overlaps found, should be 0).")


if __name__ == "__main__":
    main()
