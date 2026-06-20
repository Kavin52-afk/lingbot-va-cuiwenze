# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_oven_lift2_infer_cfg import va_oven_lift2_infer_cfg


va_oven_lift2_fdm_infer_cfg = EasyDict()
va_oven_lift2_fdm_infer_cfg.update(va_oven_lift2_infer_cfg)
va_oven_lift2_fdm_infer_cfg.__name__ = "Config: VA oven lift2 FDM infer"

# Match the FDM post-training dataset/model contract. The server can still
# override these with --model-root/--transformer-path.
va_oven_lift2_fdm_infer_cfg.dataset_path = (
    "/mnt/petrelfs/cuiwenze/datasets/Put_the_dish_into_the_oven_to_heat_it_up"
)
va_oven_lift2_fdm_infer_cfg.empty_emb_path = (
    va_oven_lift2_fdm_infer_cfg.dataset_path + "/empty_emb.pt"
)
va_oven_lift2_fdm_infer_cfg.wan22_pretrained_model_name_or_path = (
    "./checkpoints/lingbot-va-base"
)
va_oven_lift2_fdm_infer_cfg.transformer_path = (
    "./train_out/oven_fdm/checkpoints/checkpoint_step_50000/transformer"
)
va_oven_lift2_fdm_infer_cfg.save_root = "./visualization/oven_fdm"

# Section-3.4-style fast server inference: clients call compute_kv_cache=True
# after executing an action chunk, so the server keeps history in KV-cache and
# only performs a short FDM-grounded video rollout before action denoising.
va_oven_lift2_fdm_infer_cfg.use_fdm_grounded_cache = True
va_oven_lift2_fdm_infer_cfg.enable_async_kv_cache = True
va_oven_lift2_fdm_infer_cfg.fdm_fast_infer = True
va_oven_lift2_fdm_infer_cfg.num_inference_steps = 1
va_oven_lift2_fdm_infer_cfg.video_exec_step = 1
va_oven_lift2_fdm_infer_cfg.action_num_inference_steps = 35
va_oven_lift2_fdm_infer_cfg.guidance_scale = 1
va_oven_lift2_fdm_infer_cfg.action_guidance_scale = 1
va_oven_lift2_fdm_infer_cfg.attn_window = 8

# Paper Algorithm 2 FDM-grounded async inference defaults. The formal cache is
# active-context by default for OOM safety: latest real observation + previous
# executed action only. current_action/z_fdm/z_hat live only in Ctmp.
va_oven_lift2_fdm_infer_cfg.enable_fdm_async = True
va_oven_lift2_fdm_infer_cfg.fdm_async_cache_mode = "active_context"
va_oven_lift2_fdm_infer_cfg.fdm_async_chunk_size = va_oven_lift2_fdm_infer_cfg.frame_chunk_size
va_oven_lift2_fdm_infer_cfg.fdm_async_use_obs_queue = True
va_oven_lift2_fdm_infer_cfg.fdm_async_num_obs_to_keep = 1
va_oven_lift2_fdm_infer_cfg.fdm_async_max_history_chunks = 1
va_oven_lift2_fdm_infer_cfg.fdm_async_keep_z_hat_in_cache = False
va_oven_lift2_fdm_infer_cfg.fdm_async_keep_z_fdm_in_formal_cache = False
va_oven_lift2_fdm_infer_cfg.fdm_async_release_temp_cache = True
va_oven_lift2_fdm_infer_cfg.fdm_async_timing_log = True
va_oven_lift2_fdm_infer_cfg.fdm_async_memory_log = True
va_oven_lift2_fdm_infer_cfg.fdm_async_validate_fdm = False
va_oven_lift2_fdm_infer_cfg.fdm_async_recompute_on_large_error = False
va_oven_lift2_fdm_infer_cfg.fdm_async_fdm_error_threshold = 0.0
va_oven_lift2_fdm_infer_cfg.fdm_async_debug_trace = True
va_oven_lift2_fdm_infer_cfg.fdm_async_debug_save_video = False
va_oven_lift2_fdm_infer_cfg.fdm_async_obs_queue_device = "cpu"
