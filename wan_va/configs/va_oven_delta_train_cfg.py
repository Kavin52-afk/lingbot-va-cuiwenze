# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_oven_train_cfg import va_oven_train_cfg


va_oven_delta_train_cfg = EasyDict(__name__="Config: VA oven delta train")
va_oven_delta_train_cfg.update(va_oven_train_cfg)

va_oven_delta_train_cfg.save_root = "./train_out/oven_delta"
va_oven_delta_train_cfg.cfg_prob = 0.0
va_oven_delta_train_cfg.attn_window = 96

va_oven_delta_train_cfg.action_transform = "joint_delta_gripper_abs"
va_oven_delta_train_cfg.joint_delta_action_indices = ((14, 20), (21, 27))
va_oven_delta_train_cfg.joint_delta_state_keys = (
    "states.left_joint.position",
    "states.right_joint.position",
)
va_oven_delta_train_cfg.absolute_action_indices = ((28, 30),)

va_oven_delta_train_cfg.used_action_channel_ids = (
    list(range(14, 20)) + list(range(21, 27)) + list(range(28, 30))
)
inverse_used_action_channel_ids = [
    len(va_oven_delta_train_cfg.used_action_channel_ids)
] * va_oven_delta_train_cfg.action_dim
for i, j in enumerate(va_oven_delta_train_cfg.used_action_channel_ids):
    inverse_used_action_channel_ids[j] = i
va_oven_delta_train_cfg.inverse_used_action_channel_ids = inverse_used_action_channel_ids

va_oven_delta_train_cfg.norm_stat = {
    "q01": [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, -0.19569683074951172,
        -0.7618064880371094, -0.654994010925293,
        -0.5577173233032227, -0.23804092407226562,
        -0.42572689056396484, 0.0, -0.29831409454345703,
        -0.8030061721801758, -0.735102653503418,
        -0.37041282653808594, -0.18806743621826172,
        -0.38414573669433594, 0.0, 4.892042636871338,
        -0.017166614532470703,
    ],
    "q99": [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.20408916473388672,
        0.8308534622192383, 0.7843141555786133,
        0.49286651611328125, 0.2540626525878906,
        0.5020217895507812, 0.0, 0.35133838653564453,
        0.7671470642089844, 0.6141748428344727,
        0.34180164337158203, 0.17319011688232422,
        0.36812400817871094, 0.0, 4.903868198394775,
        4.903105735778809,
    ],
}
