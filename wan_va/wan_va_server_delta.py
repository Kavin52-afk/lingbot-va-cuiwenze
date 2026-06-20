# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import copy
import os
import sys
import time
import types
from functools import partial
from pathlib import Path
from PIL import Image
from diffusers.video_processor import VideoProcessor
from diffusers.utils import export_to_video

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from einops import rearrange
from tqdm import tqdm

DEPLOY_LIFT2_ROOT = Path(__file__).resolve().parent
WAM_ROOT = DEPLOY_LIFT2_ROOT.parents[1]
LINGBOT_ROOT = WAM_ROOT / "Lingbot" / "lingbot-va"
LINGBOT_WAN_VA_ROOT = LINGBOT_ROOT / "wan_va"

for path in (DEPLOY_LIFT2_ROOT, WAM_ROOT, LINGBOT_ROOT, LINGBOT_WAN_VA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    import easydict  # noqa: F401
except ModuleNotFoundError:
    easydict_module = types.ModuleType("easydict")

    class EasyDict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

        def __delattr__(self, name):
            try:
                del self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

    easydict_module.EasyDict = EasyDict
    sys.modules["easydict"] = easydict_module

from configs import VA_CONFIGS
from distributed.fsdp import shard_model
from distributed.util import _configure_model, init_distributed
from modules.utils import (
    WanVAEStreamingWrapper,
    load_text_encoder,
    load_tokenizer,
    load_transformer,
    load_vae,
)
from utils import (
    FlowMatchScheduler,
    data_seq_to_patch,
    get_mesh_id,
    init_logger,
    logger,
    run_async_server_mode,
    save_async,
)


REPO_ROOT = WAM_ROOT

OVEN_CONFIG_NAME = "oven_train"
OVEN_DELTA_CONFIG_NAME = "oven_delta_train"
OVEN_CONFIG_NAMES = (OVEN_CONFIG_NAME, OVEN_DELTA_CONFIG_NAME)
OVEN_DELTA_ACTION_TRANSFORM = "joint_delta_gripper_abs"
OVEN_ACTION_DIM = 30
OVEN_ACTION_PER_FRAME = 12
OVEN_HEIGHT = 256
OVEN_WIDTH = 256
OVEN_OBS_CAM_KEYS = [
    "images.rgb.head",
    "images.rgb.hand_left",
    "images.rgb.hand_right",
]
OVEN_DELTA_USED_ACTION_CHANNEL_IDS = (
    list(range(14, 20)) + list(range(21, 27)) + list(range(28, 30))
)
OVEN_DELTA_LEFT_JOINT_CHANNELS = tuple(range(14, 20))
OVEN_DELTA_RIGHT_JOINT_CHANNELS = tuple(range(21, 27))
OVEN_DELTA_GRIPPER_CHANNELS = tuple(range(28, 30))


def _is_none_like(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _resolve_path(path_value, *, base=REPO_ROOT):
    path = Path(str(path_value)).expanduser()
    if path.is_absolute():
        return str(path.resolve())

    for root in (base, REPO_ROOT, DEPLOY_LIFT2_ROOT, LINGBOT_ROOT, LINGBOT_WAN_VA_ROOT):
        candidate = (root / path).resolve()
        if candidate.exists():
            return str(candidate)
    return str((base / path).resolve())


def _component_path(job_config, attr_name, subdir):
    explicit = getattr(job_config, attr_name, None)
    if not _is_none_like(explicit):
        return _resolve_path(explicit)
    model_root = _resolve_path(job_config.wan22_pretrained_model_name_or_path)
    return str((Path(model_root) / subdir).resolve())


def _require_local_path(path, description):
    if not Path(str(path)).expanduser().exists():
        raise FileNotFoundError(
            f"{description} not found: {path}. "
            "Pass --model-root or the explicit component path arguments."
        )


def _validate_action_config(job_config):
    action_dim = int(job_config.action_dim)
    used_ids = list(job_config.used_action_channel_ids)
    inverse_ids = list(job_config.inverse_used_action_channel_ids)
    if not used_ids:
        raise ValueError("used_action_channel_ids must not be empty.")
    if any((idx < 0 or idx >= action_dim) for idx in used_ids):
        raise ValueError(
            f"used_action_channel_ids must be within [0, {action_dim - 1}], "
            f"got {used_ids}."
        )
    if len(inverse_ids) != action_dim:
        raise ValueError(
            "inverse_used_action_channel_ids length must match action_dim: "
            f"{len(inverse_ids)} != {action_dim}."
        )
    if max(inverse_ids) > len(used_ids) or min(inverse_ids) < 0:
        raise ValueError(
            "inverse_used_action_channel_ids values must index used channels "
            f"or the padded zero channel; got max={max(inverse_ids)} "
            f"with used_len={len(used_ids)}."
        )
    norm_stat = getattr(job_config, "norm_stat", {})
    for key in ("q01", "q99"):
        if len(norm_stat.get(key, [])) != action_dim:
            raise ValueError(
                f"norm_stat[{key!r}] length must match action_dim: "
                f"{len(norm_stat.get(key, []))} != {action_dim}."
            )


def _expected_inverse_used_action_channel_ids(used_action_channel_ids, action_dim):
    inverse_ids = [len(used_action_channel_ids)] * action_dim
    for compact_idx, channel_idx in enumerate(used_action_channel_ids):
        inverse_ids[channel_idx] = compact_idx
    return inverse_ids


def _validate_oven_config(job_config):
    expected = {
        "env_type": "none",
        "height": OVEN_HEIGHT,
        "width": OVEN_WIDTH,
        "action_dim": OVEN_ACTION_DIM,
        "action_per_frame": OVEN_ACTION_PER_FRAME,
        "obs_cam_keys": OVEN_OBS_CAM_KEYS,
    }
    for key, expected_value in expected.items():
        value = getattr(job_config, key)
        actual_value = list(value) if isinstance(expected_value, list) else value
        if actual_value != expected_value:
            raise ValueError(
                "Loaded Lingbot oven config does not match deploy server assumptions: "
                f"{key}={actual_value!r}, expected {expected_value!r}."
            )

    if getattr(job_config, "action_transform", None) == OVEN_DELTA_ACTION_TRANSFORM:
        expected_used_ids = OVEN_DELTA_USED_ACTION_CHANNEL_IDS
    else:
        expected_used_ids = list(range(OVEN_ACTION_DIM))

    expected_inverse_ids = _expected_inverse_used_action_channel_ids(
        expected_used_ids,
        OVEN_ACTION_DIM,
    )
    for key, expected_value in (
        ("used_action_channel_ids", expected_used_ids),
        ("inverse_used_action_channel_ids", expected_inverse_ids),
    ):
        actual_value = list(getattr(job_config, key))
        if actual_value != expected_value:
            raise ValueError(
                "Loaded Lingbot oven config does not match deploy server action-channel assumptions: "
                f"{key}={actual_value!r}, expected {expected_value!r}."
            )


class VA_Server:

    def __init__(self, job_config):
        self.cache_name = 'pos'
        self.job_config = job_config
        self.save_root = job_config.save_root
        self.dtype = job_config.param_dtype
        self.device = torch.device(f"cuda:{job_config.local_rank}")
        self.enable_offload = getattr(job_config, 'enable_offload', True)  # offload vae & text_encoder to save vram

        self.scheduler = FlowMatchScheduler(shift=self.job_config.snr_shift,
                                            sigma_min=0.0,
                                            extra_one_step=True)
        self.action_scheduler = FlowMatchScheduler(
            shift=self.job_config.action_snr_shift,
            sigma_min=0.0,
            extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.action_scheduler.set_timesteps(1000, training=True)

        vae_path = _component_path(job_config, "vae_path", "vae")
        tokenizer_path = _component_path(job_config, "tokenizer_path",
                                         "tokenizer")
        text_encoder_path = _component_path(job_config, "text_encoder_path",
                                            "text_encoder")
        transformer_path = _component_path(job_config, "transformer_path",
                                           "transformer")

        for component_path, desc in (
            (vae_path, "Lingbot VAE path"),
            (tokenizer_path, "Lingbot tokenizer path"),
            (text_encoder_path, "Lingbot text encoder path"),
            (transformer_path, "Lingbot transformer path"),
        ):
            _require_local_path(component_path, desc)

        logger.info("Loading Lingbot VAE from %s", vae_path)
        self.vae = load_vae(
            vae_path,
            torch_dtype=self.dtype,
            torch_device='cpu' if self.enable_offload else self.device,
        )
        self.streaming_vae = WanVAEStreamingWrapper(self.vae)

        logger.info("Loading Lingbot tokenizer from %s", tokenizer_path)
        self.tokenizer = load_tokenizer(tokenizer_path)

        logger.info("Loading Lingbot text encoder from %s", text_encoder_path)
        self.text_encoder = load_text_encoder(
            text_encoder_path,
            torch_dtype=self.dtype,
            torch_device='cpu' if self.enable_offload else self.device,
        )

        logger.info("Loading Lingbot transformer from %s", transformer_path)
        self.transformer = load_transformer(
            transformer_path,
            torch_dtype=self.dtype,
            torch_device=self.device,
            attn_mode=getattr(job_config, "attn_mode", "torch")
        )
        shard_fn = shard_model
        self.transformer = _configure_model(model=self.transformer,
                                            shard_fn=shard_fn,
                                            param_dtype=self.dtype,
                                            device=self.device,
                                            eval_mode=True,
                                            )

        self.env_type = job_config.env_type
        self.streaming_vae_half = None
        self._logged_obs_contract = False
        if self.env_type == 'robotwin_tshape':
            vae_half = load_vae(
                os.path.join(job_config.wan22_pretrained_model_name_or_path,
                             'vae'),
                torch_dtype=self.dtype,
                torch_device='cpu' if self.enable_offload else self.device,
            )
            self.streaming_vae_half = WanVAEStreamingWrapper(vae_half)

    def _get_t5_prompt_embeds(
        self,
        prompt=None,
        num_videos_per_prompt=1,
        max_sequence_length=512,
        device=None,
        dtype=None,
    ):
        device = device or self.device
        dtype = dtype or self.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        text_encoder_device = next(self.text_encoder.parameters()).device
        prompt_embeds = self.text_encoder(text_input_ids.to(text_encoder_device),
                                          mask.to(text_encoder_device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack([
            torch.cat(
                [u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
            for u in prompt_embeds
        ],
                                    dim=0)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt,
                                           seq_len, -1)

        return prompt_embeds.to(device)

    def encode_prompt(
        self,
        prompt,
        negative_prompt=None,
        do_classifier_free_guidance=True,
        num_videos_per_prompt=1,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        max_sequence_length=226,
        device=None,
        dtype=None,
    ):
        r"""
        TODO
        """
        device = device or self.device
        dtype = dtype or self.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(
                negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(
                    negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}.")
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`.")

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )
        return prompt_embeds, negative_prompt_embeds

    def normalize_latents(
        self,
        latents: torch.Tensor,
        latents_mean: torch.Tensor,
        latents_std: torch.Tensor,
    ) -> torch.Tensor:
        latents_mean = latents_mean.view(1, -1, 1, 1,
                                         1).to(device=latents.device)
        latents_std = latents_std.view(1, -1, 1, 1,
                                       1).to(device=latents.device)
        latents = ((latents.float() - latents_mean) * latents_std).to(latents)
        return latents

    def _uses_delta_action_transform(self):
        return getattr(self.job_config, "action_transform", None) == OVEN_DELTA_ACTION_TRANSFORM

    def _obs_frames(self, obs):
        frames = obs.get('obs', obs)
        if isinstance(frames, list):
            return frames
        return [frames]

    def _to_numpy_1d(self, value, key):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        value = np.asarray(value, dtype=np.float32).reshape(-1)
        if value.shape[0] != 6:
            raise ValueError(
                f"Delta action state key {key!r} must have 6 values, "
                f"got shape {value.shape}."
            )
        return value

    def _extract_delta_joint_state(self, obs, *, frame_index=-1):
        state_keys = tuple(getattr(self.job_config, "joint_delta_state_keys", ()))
        if len(state_keys) != 2:
            raise ValueError(
                "Delta action transform requires joint_delta_state_keys with "
                "left/right joint state keys."
            )

        candidates = []
        if isinstance(obs, dict):
            candidates.append(obs)
            candidates.extend(self._obs_frames(obs))
        else:
            candidates.extend(self._obs_frames({'obs': obs}))

        if candidates:
            if frame_index < 0:
                ordered_candidates = list(reversed(candidates))
            else:
                ordered_candidates = candidates[frame_index:frame_index + 1] + candidates
        else:
            ordered_candidates = []

        for candidate in ordered_candidates:
            if not isinstance(candidate, dict):
                continue
            if all(key in candidate for key in state_keys):
                left = self._to_numpy_1d(candidate[state_keys[0]], state_keys[0])
                right = self._to_numpy_1d(candidate[state_keys[1]], state_keys[1])
                return np.concatenate([left, right], axis=0)

        available = []
        for candidate in candidates:
            if isinstance(candidate, dict):
                available.extend(candidate.keys())
        raise KeyError(
            "Delta action conversion needs current joint states in obs. "
            f"Expected keys {state_keys}, available keys include {available[:20]}."
        )

    def _split_absolute_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.ndim != 3:
            raise ValueError(
                "Action must have shape [C,F,H] for delta conversion, "
                f"got {action.shape}."
            )

        if action.shape[0] == self.job_config.action_dim:
            left = action[list(OVEN_DELTA_LEFT_JOINT_CHANNELS)]
            right = action[list(OVEN_DELTA_RIGHT_JOINT_CHANNELS)]
            gripper = action[list(OVEN_DELTA_GRIPPER_CHANNELS)]
        elif action.shape[0] == len(self.job_config.used_action_channel_ids):
            left = action[0:6]
            right = action[6:12]
            gripper = action[12:14]
        else:
            raise ValueError(
                "Absolute delta feedback action must be full 30-D or compact "
                f"14-D, got C={action.shape[0]}."
            )
        return left, right, gripper

    def _delta_action_to_full_absolute(self, compact_delta_action, obs):
        joint_state = self._extract_delta_joint_state(obs)
        self._last_delta_joint_state = joint_state.copy()

        action = np.asarray(compact_delta_action, dtype=np.float32)
        if action.shape[0] != len(self.job_config.used_action_channel_ids):
            raise ValueError(
                "Delta policy output must be compact 14-D before absolute "
                f"conversion, got shape {action.shape}."
            )

        flat = rearrange(action, "c f h -> (f h) c")
        left_base = joint_state[:6].copy()
        right_base = joint_state[6:].copy()
        full_flat = np.zeros((flat.shape[0], self.job_config.action_dim),
                             dtype=np.float32)
        for step_id, step in enumerate(flat):
            left_base = left_base + step[:6]
            right_base = right_base + step[6:12]
            full_flat[step_id, list(OVEN_DELTA_LEFT_JOINT_CHANNELS)] = left_base
            full_flat[step_id, list(OVEN_DELTA_RIGHT_JOINT_CHANNELS)] = right_base
            full_flat[step_id, list(OVEN_DELTA_GRIPPER_CHANNELS)] = step[12:14]

        full_action = rearrange(
            full_flat,
            "(f h) c -> c f h",
            f=action.shape[1],
            h=action.shape[2],
        )
        return full_action

    def _absolute_action_to_delta_training_action(self, action, obs):
        if bool(obs.get("state_is_delta", False)):
            return np.asarray(action, dtype=np.float32)

        if hasattr(self, "_last_delta_joint_state"):
            joint_state = self._last_delta_joint_state.copy()
        else:
            joint_state = self._extract_delta_joint_state(obs, frame_index=0)

        left_abs, right_abs, gripper_abs = self._split_absolute_action(action)
        flat_left = rearrange(left_abs, "c f h -> (f h) c")
        flat_right = rearrange(right_abs, "c f h -> (f h) c")
        flat_gripper = rearrange(gripper_abs, "c f h -> (f h) c")

        left_base = joint_state[:6].copy()
        right_base = joint_state[6:].copy()
        compact_flat = np.zeros((flat_left.shape[0],
                                 len(self.job_config.used_action_channel_ids)),
                                dtype=np.float32)
        for step_id, (left_step, right_step, gripper_step) in enumerate(
                zip(flat_left, flat_right, flat_gripper)):
            compact_flat[step_id, 0:6] = left_step - left_base
            compact_flat[step_id, 6:12] = right_step - right_base
            compact_flat[step_id, 12:14] = gripper_step
            left_base = left_step.copy()
            right_base = right_step.copy()

        compact_action = rearrange(
            compact_flat,
            "(f h) c -> c f h",
            f=left_abs.shape[1],
            h=left_abs.shape[2],
        )
        self._last_delta_joint_state = np.concatenate([left_base, right_base],
                                                      axis=0)
        return compact_action

    def preprocess_action(self, action):
        action_model_input = torch.from_numpy(action)
        CA, FA, HA = action_model_input.shape  # C, F, H
        action_model_input_paded = F.pad(action_model_input,
                                         [0, 0, 0, 0, 0, 1],
                                         mode='constant',
                                         value=0)

        action_model_input = action_model_input_paded[
            self.job_config.inverse_used_action_channel_ids]

        if self.action_norm_method == 'quantiles':
            action_model_input = (action_model_input - self.actions_q01) / (
                self.actions_q99 - self.actions_q01 + 1e-6) * 2. - 1.
        else:
            raise NotImplementedError
        return action_model_input.unsqueeze(0).unsqueeze(-1)  # B, C, F, H, W

    def postprocess_action(self, action):
        action = action.cpu()  # B, C, F, H, W

        action = action[0, ..., 0]  #C, F, H
        if self.action_norm_method == 'quantiles':
            action = (action + 1) / 2 * (self.actions_q99 - self.actions_q01 +
                                         1e-6) + self.actions_q01
        else:
            raise NotImplementedError
        action = action.squeeze(0).detach().cpu().numpy()
        return action[self.job_config.used_action_channel_ids]
    
    def _repeat_input_for_cfg(self, input_dict):
        if self.use_cfg:
            input_dict['noisy_latents'] = input_dict['noisy_latents'].repeat(2, 1, 1, 1, 1)
            input_dict['text_emb'] = torch.cat([self.prompt_embeds.to(self.dtype).clone(), self.negative_prompt_embeds.to(self.dtype).clone()], dim=0)
            input_dict['grid_id'] = input_dict['grid_id'][None].repeat(2, 1, 1)
            input_dict['timesteps'] = input_dict['timesteps'][None].repeat(2, 1)
        else:
            input_dict['grid_id'] = input_dict['grid_id'][None]
            input_dict['timesteps'] = input_dict['timesteps'][None]
        return input_dict

    def _prepare_latent_input(self,
                              latent_model_input,
                              action_model_input,
                              latent_t=0,
                              action_t=0,
                              latent_cond=None,
                              action_cond=None,
                              frame_st_id=0,
                              patch_size=(1, 2, 2)):
        logger.info(f"FRAME START ID: {frame_st_id}")
        input_dict = dict()
        if latent_model_input is not None:
            input_dict['latent_res_lst'] = {
                'noisy_latents':
                latent_model_input,
                'timesteps':
                torch.ones([latent_model_input.shape[2]],
                           dtype=torch.float32,
                           device=self.device) * latent_t,
                'grid_id':
                get_mesh_id(latent_model_input.shape[-3] // patch_size[0],
                            latent_model_input.shape[-2] // patch_size[1],
                            latent_model_input.shape[-1] // patch_size[2], 0,
                            1, frame_st_id).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
            }
            if latent_cond is not None:
                input_dict['latent_res_lst'][
                    'noisy_latents'][:, :, 0:1] = latent_cond[:, :, 0:1]
                input_dict['latent_res_lst']['timesteps'][0:1] *= 0

        if action_model_input is not None:
            input_dict['action_res_lst'] = {
                'noisy_latents':
                action_model_input,
                'timesteps':
                torch.ones([action_model_input.shape[2]],
                           dtype=torch.float32,
                           device=self.device) * action_t,
                'grid_id':
                get_mesh_id(action_model_input.shape[-3],
                            action_model_input.shape[-2],
                            action_model_input.shape[-1],
                            1,
                            1,
                            frame_st_id,
                            action=True).to(self.device),
                'text_emb':
                self.prompt_embeds.to(self.dtype).clone(),
            }

            if action_cond is not None:
                input_dict['action_res_lst'][
                    'noisy_latents'][:, :, 0:1] = action_cond[:, :, 0:1]
                input_dict['action_res_lst']['timesteps'][0:1] *= 0
            input_dict['action_res_lst']['noisy_latents'][:, ~self.
                                                          action_mask] *= 0
        return input_dict

    def _encode_obs(self, obs):
        images = obs['obs']
        if not isinstance(images, list):
            images = [images]
        if len(images) < 1:
            return None
        videos = []
        for k_i, k in enumerate(self.job_config.obs_cam_keys):
            if self.env_type == 'robotwin_tshape':
                if k_i == 0:  # camera high
                    height_i, width_i = self.height, self.width
                else:
                    height_i, width_i = self.height // 2, self.width // 2
            else:
                height_i, width_i = self.height, self.width

            history_images = []
            for frame_idx, each in enumerate(images):
                if k not in each:
                    raise KeyError(
                        f"Missing observation camera key {k!r} at history "
                        f"index {frame_idx}. Expected ordered keys: "
                        f"{list(self.job_config.obs_cam_keys)}. "
                        f"Available keys: {list(each.keys())}"
                    )
                image = np.asarray(each[k])
                if image.ndim != 3 or image.shape[-1] < 3:
                    raise ValueError(
                        f"Observation camera {k!r} must have shape [H,W,3], "
                        f"got {image.shape}."
                    )
                history_images.append(image[..., :3])

            if not self._logged_obs_contract:
                obs_summary = {
                    key: {
                        'shape': tuple(np.asarray(images[0][key]).shape),
                        'dtype': str(np.asarray(images[0][key]).dtype),
                        'mean': float(np.asarray(images[0][key], dtype=np.float32).mean()),
                    }
                    for key in self.job_config.obs_cam_keys
                    if key in images[0]
                }
                logger.info(
                    "Lingbot obs camera order=%s first_frame_summary=%s",
                    list(self.job_config.obs_cam_keys),
                    obs_summary,
                )
                self._logged_obs_contract = True

            history_video_k = torch.from_numpy(
                np.stack(history_images)).float().permute(3, 0, 1, 2)
            history_video_k = F.interpolate(history_video_k,
                                            size=(height_i, width_i),
                                            mode='bilinear',
                                            align_corners=False).unsqueeze(0)
            videos.append(history_video_k)

        if self.env_type == 'robotwin_tshape':
            videos_high = videos[0] / 255.0 * 2.0 - 1.0
            videos_left_and_right = torch.cat(videos[1:],
                                              dim=0) / 255.0 * 2.0 - 1.0
            vae_device = next(self.streaming_vae.vae.parameters()).device
            enc_out_high = self.streaming_vae.encode_chunk(
                videos_high.to(vae_device).to(self.dtype))
            enc_out_left_and_right = self.streaming_vae_half.encode_chunk(
                videos_left_and_right.to(vae_device).to(self.dtype))
            enc_out = torch.cat([
                torch.cat(enc_out_left_and_right.split(1, dim=0), dim=-1),
                enc_out_high
            ],
                                dim=-2)
        else:
            videos = torch.cat(videos, dim=0) / 255.0 * 2.0 - 1.0
            vae_device = next(self.streaming_vae.vae.parameters()).device
            videos_chunk = videos.to(vae_device).to(self.dtype)
            enc_out = self.streaming_vae.encode_chunk(videos_chunk)

        mu, logvar = torch.chunk(enc_out, 2, dim=1)
        latents_mean = torch.tensor(self.vae.config.latents_mean).to(mu.device)
        latents_std = torch.tensor(self.vae.config.latents_std).to(mu.device)
        mu_norm = self.normalize_latents(mu, latents_mean, 1.0 / latents_std)
        video_latent = torch.cat(mu_norm.split(1, dim=0), dim=-1)
        return video_latent.to(self.device)

    def _reset(self, prompt=None):
        logger.info('Reset.')
        self.use_cfg = (self.job_config.guidance_scale > 1) or (self.job_config.action_guidance_scale > 1)
        #### Reset all parameters
        self.frame_st_id = 0
        self.init_latent = None
        #### clean vae and transformer cache
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()

        self.action_per_frame = self.job_config.action_per_frame
        self.height, self.width = self.job_config.height, self.job_config.width

        if self.env_type == 'robotwin_tshape':
            self.latent_height, self.latent_width = (
                (self.height // 16) * 3) // 2, self.width // 16
            self.streaming_vae_half.clear_cache()
        else:
            self.latent_height, self.latent_width = self.height // 16, self.width // 16 * len(
                self.job_config.obs_cam_keys)

        patch_size = self.job_config.patch_size
        latent_token_per_chunk = (self.job_config.frame_chunk_size *
                                  self.latent_height * self.latent_width) // (
                                      patch_size[0] * patch_size[1] *
                                      patch_size[2])
        action_token_per_chunk = self.job_config.frame_chunk_size * self.action_per_frame
        self.transformer.create_empty_cache(self.cache_name,
                                            self.job_config.attn_window,
                                            latent_token_per_chunk,
                                            action_token_per_chunk,
                                            dtype=self.dtype,
                                            device=self.device,
                                            batch_size = 2 if self.use_cfg else 1
                                            )

        self.action_mask = torch.zeros([self.job_config.action_dim]).bool()
        self.action_mask[self.job_config.used_action_channel_ids] = True

        self.actions_q01 = torch.tensor(self.job_config.norm_stat['q01'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.actions_q99 = torch.tensor(self.job_config.norm_stat['q99'],
                                        dtype=torch.float32).reshape(-1, 1, 1)
        self.action_norm_method = self.job_config.action_norm_method

        ##### get prompt
        if prompt is None:
            self.prompt_embeds = self.negative_prompt_embeds = None
        else:
            self.prompt_embeds, self.negative_prompt_embeds = self.encode_prompt(
                prompt=prompt,
                negative_prompt=None,
                do_classifier_free_guidance=self.job_config.guidance_scale > 1,
                num_videos_per_prompt=1,
                prompt_embeds=None,
                negative_prompt_embeds=None,
                max_sequence_length=512,
                device=self.device,
                dtype=self.dtype,
            )

        self.exp_name = f"{prompt}_{time.strftime('%Y%m%d_%H%M%S')}" if prompt else "default"
        self.exp_save_root = os.path.join(self.save_root, 'real', self.exp_name)
        os.makedirs(self.exp_save_root, exist_ok=True)
        torch.cuda.empty_cache()

    def _infer(self, obs, frame_st_id=0):
        frame_chunk_size = self.job_config.frame_chunk_size
        if frame_st_id == 0:
            init_latent = self._encode_obs(obs)
            self.init_latent = init_latent

        latents = torch.randn(1,
                              48,
                              frame_chunk_size,
                              self.latent_height,
                              self.latent_width,
                              device=self.device,
                              dtype=self.dtype)
        actions = torch.randn(1,
                              self.job_config.action_dim,
                              frame_chunk_size,
                              self.action_per_frame,
                              1,
                              device=self.device,
                              dtype=self.dtype)

        video_inference_step = self.job_config.num_inference_steps
        action_inference_step = self.job_config.action_num_inference_steps
        video_step = self.job_config.video_exec_step

        self.scheduler.set_timesteps(video_inference_step)
        self.action_scheduler.set_timesteps(action_inference_step)
        timesteps = self.scheduler.timesteps
        action_timesteps = self.action_scheduler.timesteps

        timesteps = F.pad(timesteps, (0, 1), mode='constant', value=0)

        if video_step != -1:
            timesteps = timesteps[:video_step]

        action_timesteps = F.pad(
            action_timesteps,
            (0,
             1),  # pad 1 element at the end (right side) of the last dimension
            mode='constant',
            value=0)

        with (
                torch.no_grad(),
        ):
            # 1. Video Generation Loop
            for i, t in enumerate(tqdm(timesteps)):
                last_step = i == len(timesteps) - 1
                latent_cond = init_latent[:, :, 0:1].to(
                    self.dtype) if frame_st_id == 0 else None
                input_dict = self._prepare_latent_input(
                    latents,
                    None,
                    t,
                    t,
                    latent_cond,
                    None,
                    frame_st_id=frame_st_id)

                video_noise_pred = self.transformer(
                    self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=False)

                if not last_step or video_step != -1:
                    video_noise_pred = data_seq_to_patch(
                        self.job_config.patch_size, video_noise_pred,
                        frame_chunk_size, self.latent_height,
                        self.latent_width, batch_size=2 if self.use_cfg else 1)
                    if self.job_config.guidance_scale > 1:
                        video_noise_pred = video_noise_pred[1:] + self.job_config.guidance_scale * (video_noise_pred[:1] - video_noise_pred[1:])
                    else:
                        video_noise_pred = video_noise_pred[:1]
                    latents = self.scheduler.step(video_noise_pred,
                                                  t,
                                                  latents,
                                                  return_dict=False)

                latents[:, :, 0:1] = latent_cond if frame_st_id == 0 else latents[:, :, 0:1]

            for i, t in enumerate(tqdm(action_timesteps)):
                last_step = i == len(action_timesteps) - 1
                action_cond = torch.zeros(
                    [
                        1, self.job_config.action_dim, 1,
                        self.action_per_frame, 1
                    ],
                    device=self.device,
                    dtype=self.dtype) if frame_st_id == 0 else None

                input_dict = self._prepare_latent_input(
                    None,
                    actions,
                    t,
                    t,
                    None,
                    action_cond,
                    frame_st_id=frame_st_id)
                action_noise_pred = self.transformer(
                    self._repeat_input_for_cfg(input_dict['action_res_lst']),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=True)

                if not last_step:
                    action_noise_pred = rearrange(action_noise_pred,
                                                  'b (f n) c -> b c f n 1',
                                                  f=frame_chunk_size)
                    if self.job_config.action_guidance_scale > 1:
                        action_noise_pred = action_noise_pred[1:] + self.job_config.action_guidance_scale * (action_noise_pred[:1] - action_noise_pred[1:])
                    else:
                        action_noise_pred = action_noise_pred[:1]
                    actions = self.action_scheduler.step(action_noise_pred,
                                                         t,
                                                         actions,
                                                         return_dict=False)

                actions[:, :, 0:1] = action_cond if frame_st_id == 0 else actions[:, :, 0:1]

        actions[:, ~self.action_mask] *= 0

        save_async(latents, os.path.join(self.exp_save_root, f'latents_{frame_st_id}.pt'))
        save_async(actions, os.path.join(self.exp_save_root, f'actions_{frame_st_id}.pt'))

        actions = self.postprocess_action(actions)
        if self._uses_delta_action_transform():
            actions = self._delta_action_to_full_absolute(actions, obs)
        torch.cuda.empty_cache()
        return actions, latents

    def _compute_kv_cache(self, obs):
        ### optional async save obs for debug
        self.transformer.clear_pred_cache(self.cache_name)
        save_async(obs['obs'], os.path.join(self.exp_save_root, f'obs_data_{self.frame_st_id}.pt'))
        latent_model_input = self._encode_obs(obs)
        if self.frame_st_id == 0:
            latent_model_input = torch.cat(
                [self.init_latent, latent_model_input],
                dim=2) if latent_model_input is not None else self.init_latent

        action = obs['state']
        if self._uses_delta_action_transform():
            action = self._absolute_action_to_delta_training_action(action, obs)
        action_model_input = self.preprocess_action(action)
        action_model_input = action_model_input.to(latent_model_input)
        logger.info(
            f"get KV cache obs: {latent_model_input.shape} {action_model_input.shape}"
        )
        input_dict = self._prepare_latent_input(latent_model_input,
                                                action_model_input,
                                                frame_st_id=self.frame_st_id)

        with (
                torch.no_grad(),
        ):
            self.transformer(self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=False)

            self.transformer(self._repeat_input_for_cfg(input_dict['action_res_lst']),
                             update_cache=2,
                             cache_name=self.cache_name,
                             action_mode=True)
        torch.cuda.empty_cache()
        self.frame_st_id += latent_model_input.shape[2]

    @torch.no_grad()
    def infer(self, obs):
        reset = obs.get('reset', False)
        prompt = obs.get('prompt', None)
        compute_kv_cache = obs.get('compute_kv_cache', False)

        if reset:
            logger.info(f"******************* Reset server ******************")
            self._reset(prompt=prompt)
            return dict()
        elif compute_kv_cache:
            logger.info(
                f"################# Compute KV Cache #################")
            self._compute_kv_cache(obs)
            return dict()
        else:
            logger.info(f"################# Infer One Chunk #################")
            action, _ = self._infer(obs, frame_st_id=self.frame_st_id)
            return dict(action=action)
    
    def decode_one_video(self, latents, output_type):
        latents = latents.to(self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents = latents / latents_std + latents_mean
        video = self.vae.decode(latents, return_dict=False)[0]
        video = self.video_processor.postprocess_video(video, output_type=output_type)
        return video
    
    def load_init_obs(self):
        imf_dict = {v: np.array(Image.open(os.path.join(self.job_config.input_img_path, f"{v}.png")).convert("RGB")) for v in self.job_config.obs_cam_keys}
        init_obs = {}
        init_obs['obs'] = [imf_dict]
        return init_obs
    
    @torch.no_grad()
    def generate(self):
        self.video_processor = VideoProcessor(vae_scale_factor=1)
        self._reset(self.job_config.prompt)
        init_obs = self.load_init_obs()
        pred_latent_lst = []
        pred_action_lst = []
        for chunk_id in range(self.job_config.num_chunks_to_infer):
            actions, latents = self._infer(init_obs, frame_st_id=(chunk_id * self.job_config.frame_chunk_size))
            actions = torch.from_numpy(actions)
            pred_latent_lst.append(latents)
            pred_action_lst.append(actions)
        pred_latent = torch.cat(pred_latent_lst, dim=2)
        pred_action = torch.cat(pred_action_lst, dim=1).flatten(1)
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half:
            self.streaming_vae_half.clear_cache()
        del self.transformer
        del self.streaming_vae_half
        del self.text_encoder
        torch.cuda.empty_cache()
        
        # Move VAE to GPU for decoding
        if self.enable_offload:
            self.vae = self.vae.to(self.device).to(self.dtype)
        
        decoded_video = self.decode_one_video(pred_latent, 'np')[0]
        export_to_video(decoded_video, os.path.join(self.save_root, "demo.mp4"), fps=10)

def run(args):    
    if args.config_name not in VA_CONFIGS:
        raise ValueError(
            f"Unknown Lingbot config-name {args.config_name!r}. "
            f"Available: {sorted(VA_CONFIGS)}"
        )

    config = copy.deepcopy(VA_CONFIGS[args.config_name])
    port = config.port if args.port is None else args.port
    if args.save_root is not None:
        config.save_root = _resolve_path(args.save_root)
    if args.model_root is not None:
        config.wan22_pretrained_model_name_or_path = _resolve_path(args.model_root)
    for arg_name in ("vae_path", "tokenizer_path", "text_encoder_path",
                     "transformer_path"):
        value = getattr(args, arg_name)
        if value is not None:
            setattr(config, arg_name, _resolve_path(value))
    if args.attn_mode is not None:
        config.attn_mode = args.attn_mode

    _validate_action_config(config)
    if args.config_name in OVEN_CONFIG_NAMES:
        _validate_oven_config(config)
    for attr_name, subdir, desc in (
        ("vae_path", "vae", "Lingbot VAE path"),
        ("tokenizer_path", "tokenizer", "Lingbot tokenizer path"),
        ("text_encoder_path", "text_encoder", "Lingbot text encoder path"),
        ("transformer_path", "transformer", "Lingbot transformer path"),
    ):
        _require_local_path(_component_path(config, attr_name, subdir), desc)
    logger.info(
        "Lingbot config check: config_name=%s action_dim=%s action_per_frame=%s "
        "used_action_channel_ids_len=%s inverse_used_action_channel_ids_len=%s "
        "action_transform=%s infer_mode=%s host=%s port=%s attn_mode=%s obs_cam_keys=%s "
        "used_action_channel_ids=%s model_root=%s transformer_path=%s",
        args.config_name,
        getattr(config, "action_dim", None),
        getattr(config, "action_per_frame", None),
        len(getattr(config, "used_action_channel_ids", [])),
        len(getattr(config, "inverse_used_action_channel_ids", [])),
        getattr(config, "action_transform", None),
        getattr(config, "infer_mode", None),
        getattr(config, "host", None),
        port,
        getattr(config, "attn_mode", None),
        list(getattr(config, "obs_cam_keys", [])),
        list(getattr(config, "used_action_channel_ids", [])),
        getattr(config, "wan22_pretrained_model_name_or_path", None),
        getattr(config, "transformer_path", None),
    )
    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    init_distributed(world_size, local_rank, rank)
    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size
    model = VA_Server(config)
    if config.infer_mode == 'i2va':
        logger.info(f"******************************USE I2AV mode******************************")
        model.generate()
    elif config.infer_mode == 'server':
        logger.info(f"******************************USE Server mode******************************")
        run_async_server_mode(model, local_rank, config.host, port)
    else:
        raise ValueError(f"Unknown infer mode: {config.infer_mode}")

def main():
    """
    TODO
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-name",
        type=str,
        required=False,
        default='robotwin',
        choices=sorted(VA_CONFIGS),
        help="config name.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help='(start) port'
    )
    parser.add_argument(
        "--save-root",
        "--save_root",
        dest="save_root",
        type=str,
        default=None,
        help='save root'
    )
    parser.add_argument(
        "--model-root",
        type=str,
        default=None,
        help="Model root containing vae/tokenizer/text_encoder/transformer.",
    )
    parser.add_argument("--vae-path", type=str, default=None)
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--text-encoder-path", type=str, default=None)
    parser.add_argument(
        "--transformer-path",
        type=str,
        default=None,
        help="Fine-tuned transformer directory. Overrides model-root/transformer.",
    )
    parser.add_argument(
        "--attn-mode",
        type=str,
        default=None,
        help="Attention implementation passed to load_transformer.",
    )
    args = parser.parse_args()
    run(args)
    logger.info("Finish all process!!!!!!!!!!!!")


if __name__ == "__main__":
    init_logger()
    main()
