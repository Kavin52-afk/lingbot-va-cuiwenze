# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from easydict import EasyDict

from .va_robotwin_cfg import va_robotwin_cfg


va_oven_train_cfg = EasyDict(__name__="Config: VA oven train")
va_oven_train_cfg.update(va_robotwin_cfg)

va_oven_train_cfg.wan22_pretrained_model_name_or_path = (
    "/mnt/inspurfs/eb3d_t/gaochao/codes/abab/lingbot-va/checkpoints/lingbot-va-base"
)
va_oven_train_cfg.dataset_path = (
    "/mnt/inspurfs/eb3d_t/gaochao/codes/abab/lingbot-va/"
    "dataset/Put_the_dish_into_the_oven_to_heat_it_up"
)
va_oven_train_cfg.empty_emb_path = (
    va_oven_train_cfg.dataset_path + "/empty_emb.pt"
)

va_oven_train_cfg.env_type = "none"
va_oven_train_cfg.height = 256
va_oven_train_cfg.width = 256
va_oven_train_cfg.action_dim = 30
va_oven_train_cfg.action_per_frame = 12
va_oven_train_cfg.obs_cam_keys = [
    "images.rgb.head",
    "images.rgb.hand_left",
    "images.rgb.hand_right",
]

va_oven_train_cfg.enable_wandb = False
va_oven_train_cfg.dataset_init_worker = 128
va_oven_train_cfg.load_worker = 8
va_oven_train_cfg.save_interval = 1000
va_oven_train_cfg.gc_interval = 50
va_oven_train_cfg.cfg_prob = 0.1

va_oven_train_cfg.learning_rate = 1e-5
va_oven_train_cfg.beta1 = 0.9
va_oven_train_cfg.beta2 = 0.95
va_oven_train_cfg.weight_decay = 0.1
va_oven_train_cfg.warmup_steps = 10
va_oven_train_cfg.batch_size = 1
va_oven_train_cfg.gradient_accumulation_steps = 1
va_oven_train_cfg.num_steps = 50000
va_oven_train_cfg.save_root = "./train_out/oven"

va_oven_train_cfg.used_action_channel_ids = list(range(30))
va_oven_train_cfg.inverse_used_action_channel_ids = list(range(30))
va_oven_train_cfg.action_norm_method = "quantiles"
va_oven_train_cfg.norm_stat = {
    "q01": [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, -0.4755096435546875,
        -0.01430511474609375, -0.00896453857421875,
        -0.9203100204467773, -0.3427553176879883,
        -0.4270620346069336, 0.0, -0.34239286184310913,
        -0.01125335693359375, -0.00286102294921875,
        -0.6525135040283203, -0.3347444534301758,
        -0.12684059143066406, 0.0, 4.892042636871338,
        -0.017166614532470703,
    ],
    "q99": [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.19588756561279297,
        1.9834823608398438, 1.9220647811889648,
        0.4377431869506836, 0.4266805648803711,
        0.9714279174804688, 0.0, 0.5365457534790039,
        2.5785837173461914, 2.183375358581543,
        0.4530019760131836, 0.22831344604492188,
        0.9573125839233398, 0.0, 4.903868198394775,
        4.903105735778809,
    ],
}
