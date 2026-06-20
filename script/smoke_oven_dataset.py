#!/usr/bin/env python3
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAN_VA_DIR = os.path.join(ROOT_DIR, "wan_va")
CACHE_DIR = os.path.join(ROOT_DIR, "checkpoints", "huggingface_cache")
os.environ.setdefault("HF_HOME", CACHE_DIR)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(CACHE_DIR, "datasets"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(CACHE_DIR, "hub"))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
CONFIGS_DIR = os.path.join(WAN_VA_DIR, "configs")
DATASET_DIR = os.path.join(WAN_VA_DIR, "dataset")
for path in ["/mnt/hwfile/cuiwenze/env/wam_lerobot_site", WAN_VA_DIR, CONFIGS_DIR, DATASET_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

from configs import VA_CONFIGS
from dataset import MultiLatentLeRobotDataset


def main():
    cfg = VA_CONFIGS["oven_train"]
    cfg.dataset_init_worker = 1
    cfg.load_worker = 0
    cfg.cfg_prob = 0.0
    print("config=oven_train")
    print(f"dataset_path={cfg.dataset_path}")
    print(f"empty_emb_path={cfg.empty_emb_path}")
    print(f"model_path={cfg.wan22_pretrained_model_name_or_path}")
    dset = MultiLatentLeRobotDataset(config=cfg, num_init_worker=1)
    print(f"dataset_len={len(dset)}")
    sample = dset[0]
    for key in ["latents", "actions", "actions_mask", "text_emb"]:
        value = sample[key]
        dtype = getattr(value, "dtype", type(value))
        shape = tuple(value.shape) if hasattr(value, "shape") else None
        print(f"{key}: shape={shape} dtype={dtype}")


if __name__ == "__main__":
    main()
