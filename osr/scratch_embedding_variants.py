"""
Scratch harness -- NOT part of the production E1-E4 pipeline.

Computes embeddings once for seed 42 (the slow part), caches them to disk,
then lets successive embedding-based OOD scoring variants be tried against
the same cached embeddings without re-running feature extraction + FP32
inference each time. Delete or ignore once the "try one by one" exploration
is done; nothing here is wired into run_osr_experiments.sh.
"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osr_common as C

RUN_DIR = "/home/muneim/Dropbox/Conda/mynanet/results_mygardenbird_1_linux/1o_mbv3_matchbox_mels64_drop05_rand42_warm70_mixup0.2_split80:10:10_linux"
FLAT_DIR = "/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz"
SPLITS_CSV = "/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv"
OOD_SPECIES_DIR = "/Volumes/Evo/MYGARDENBIRD/mygardenbirdplus16khz"
OOD_NONBIRD_DIR = "/Volumes/Evo/SEABAD/negative"
CACHE = "/tmp/claude-1000/-home-muneim-Dropbox-Thesis/b94a04c2-5960-4f02-bf94-5d5d45a4af72/scratchpad/osr_embed_cache_seed42.pkl"


def build_cache():
    keras_path = os.path.join(RUN_DIR, "model_fp32.keras")
    gmin, gmax = C.get_global_stats(RUN_DIR, FLAT_DIR, SPLITS_CSV, 64)

    splits = {}
    with open(SPLITS_CSV) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('file_id'):
                continue
            k, v = line.split(',')[:2]
            splits[k.strip()] = v.strip()
    train_ids = {k + '.wav' for k, v in splits.items() if v == 'train'}
    test_ids = {k + '.wav' for k, v in splits.items() if v == 'test'}

    classes = C.get_class_order(RUN_DIR)
    cls_idx = {c: i for i, c in enumerate(classes)}

    print("featurising ID test...")
    X_id, lab_id, _ = C.featurise_dir(FLAT_DIR, gmin, gmax, 64, allowed_files=test_ids)
    y_id = np.array([cls_idx[l] for l in lab_id])

    print("featurising ID train...")
    X_tr, lab_tr, _ = C.featurise_dir(FLAT_DIR, gmin, gmax, 64, allowed_files=train_ids)
    y_tr = np.array([cls_idx[l] for l in lab_tr])

    print("FP32 inference (ID)...")
    lg_id, em_id = C.fp32_logits_and_embeddings(keras_path, X_id)
    lg_tr, em_tr = C.fp32_logits_and_embeddings(keras_path, X_tr)

    print("featurising + inferring OOD tier-1 (non-bird)...")
    X1, _ = C.featurise_flat(OOD_NONBIRD_DIR, gmin, gmax, 64, limit=1200)
    lg_o1, em_o1 = C.fp32_logits_and_embeddings(keras_path, X1)

    print("featurising + inferring OOD tier-2 (unknown species)...")
    X2, lab2, _ = C.featurise_dir(OOD_SPECIES_DIR, gmin, gmax, 64)
    lg_o2, em_o2 = C.fp32_logits_and_embeddings(keras_path, X2)

    data = dict(y_id=y_id, y_tr=y_tr, lg_id=lg_id, em_id=em_id, lg_tr=lg_tr, em_tr=em_tr,
                lg_o1=lg_o1, em_o1=em_o1, lg_o2=lg_o2, em_o2=em_o2, lab2=lab2, classes=classes)
    with open(CACHE, 'wb') as fh:
        pickle.dump(data, fh)
    print(f"cached to {CACHE}")
    return data


def load_cache():
    with open(CACHE, 'rb') as fh:
        return pickle.load(fh)


if __name__ == "__main__":
    if os.path.exists(CACHE) and "--rebuild" not in sys.argv:
        print(f"using existing cache {CACHE} (pass --rebuild to recompute)")
    else:
        build_cache()
