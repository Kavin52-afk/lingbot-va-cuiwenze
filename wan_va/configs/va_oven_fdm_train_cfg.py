# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_oven_train_cfg import va_oven_train_cfg


va_oven_fdm_train_cfg = EasyDict()
va_oven_fdm_train_cfg.update(va_oven_train_cfg)
va_oven_fdm_train_cfg.__name__ = "Config: VA oven FDM train"

va_oven_fdm_train_cfg.dataset_path = (
    "/mnt/petrelfs/cuiwenze/datasets/Put_the_dish_into_the_oven_to_heat_it_up"
)
va_oven_fdm_train_cfg.empty_emb_path = (
    va_oven_fdm_train_cfg.dataset_path + "/empty_emb.pt"
)
va_oven_fdm_train_cfg.save_root = "./train_out/oven_fdm"
va_oven_fdm_train_cfg.save_interval = 400

# FDM post-training config. This enables the section-3.4 forward dynamics loss.
va_oven_fdm_train_cfg.enable_fdm_loss = True
va_oven_fdm_train_cfg.fdm_loss_weight = 1.0
va_oven_fdm_train_cfg.fdm_loss_warmup_steps = 0
va_oven_fdm_train_cfg.fdm_horizon = 1
va_oven_fdm_train_cfg.fdm_history_len = 1
va_oven_fdm_train_cfg.fdm_chunk_size = 1
va_oven_fdm_train_cfg.fdm_window_size = 8
va_oven_fdm_train_cfg.fdm_loss_future_only = True
va_oven_fdm_train_cfg.fdm_keep_current_obs_clean = True
va_oven_fdm_train_cfg.fdm_use_gt_action_condition = True
va_oven_fdm_train_cfg.fdm_extra_forward = True
va_oven_fdm_train_cfg.fdm_noisy_history_prob = 0.5
va_oven_fdm_train_cfg.fdm_noisy_history_s_min = 0.5
va_oven_fdm_train_cfg.fdm_noisy_history_s_max = 1.0
