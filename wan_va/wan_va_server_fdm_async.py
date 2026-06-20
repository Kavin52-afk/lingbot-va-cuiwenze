# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import argparse
import hashlib
import os
import sys
import time
import concurrent.futures
import threading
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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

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
    save_async,
)
from utils.sever_utils import DistributedModelWrapper, worker_loop
from utils.Simple_Remote_Infer.deploy.websocket_policy_server_fdm_async import WebsocketPolicyServer


WAN_VA_ROOT = Path(__file__).resolve().parent
REPO_ROOT = WAN_VA_ROOT.parent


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

    for root in (base, REPO_ROOT, WAN_VA_ROOT):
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


class VA_Server:

    def __init__(self, job_config):
        self.cache_name = 'pos'
        self.temp_cache_name = 'pos_fdm_tmp'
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
        self._fdm_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._fdm_future = None
        self._fdm_round_id = None
        self._fdm_state_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._latest_real_feedback = None
        self._last_prefetch_round_id_started = None
        self._cache_epoch = 0
        self._committed_feedback_results = {}
        self._fdm_jobs = {}
        self._fdm_futures = {}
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

    def _update_hash_with_array(self, h, value):
        array = np.asarray(value)
        h.update(str(tuple(array.shape)).encode("utf-8"))
        h.update(str(array.dtype).encode("utf-8"))
        h.update(np.ascontiguousarray(array).view(np.uint8))

    def _fingerprint_obs(self, obs):
        images = obs.get("obs", [])
        if not isinstance(images, list):
            images = [images]
        h = hashlib.blake2b(digest_size=16)
        h.update(str(len(images)).encode("utf-8"))
        for frame_idx, frame in enumerate(images):
            h.update(str(frame_idx).encode("utf-8"))
            for key in self.job_config.obs_cam_keys:
                if key not in frame:
                    raise KeyError(
                        f"Missing observation camera key {key!r} while "
                        f"fingerprinting feedback obs at history index {frame_idx}."
                    )
                h.update(key.encode("utf-8"))
                self._update_hash_with_array(h, np.asarray(frame[key])[..., :3])
        return h.hexdigest()

    def _fingerprint_action(self, action):
        h = hashlib.blake2b(digest_size=16)
        self._update_hash_with_array(h, action)
        return h.hexdigest()

    def _obs_step_metadata(self, obs):
        metadata_keys = (
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "step",
            "obs_step",
            "feedback_step",
            "feedback_frame_st_id",
            "prefetch_base_frame_st_id",
            "expected_frame_st_id_before",
            "round_id",
            "feedback_round_id",
            "prefetch_round_id",
            "episode_id",
            "cache_epoch",
        )
        return {key: obs.get(key) for key in metadata_keys if key in obs}

    def _require_job_field(self, obs, key):
        if key not in obs or obs[key] is None:
            raise ValueError(f"feedback_and_fdm_prefetch requires {key}.")
        return obs[key]

    def _make_feedback_id(
        self,
        *,
        cache_epoch,
        episode_id,
        feedback_round_id,
        expected_frame_st_id_before,
        obs_fingerprint,
        action_fingerprint,
    ):
        return (
            int(cache_epoch),
            str(episode_id),
            str(feedback_round_id),
            int(expected_frame_st_id_before),
            str(obs_fingerprint),
            str(action_fingerprint),
        )

    def _new_job_state(self, obs):
        round_id = self._require_job_field(obs, "prefetch_round_id")
        deadline_ms = obs.get("deadline_ms", None)
        now = time.perf_counter()
        return {
            "prefetch_round_id": round_id,
            "status": "queued",
            "cache_epoch": int(self._require_job_field(obs, "cache_epoch")),
            "episode_id": self._require_job_field(obs, "episode_id"),
            "feedback_round_id": self._require_job_field(obs, "feedback_round_id"),
            "expected_frame_st_id_before": int(self._require_job_field(obs, "expected_frame_st_id_before")),
            "deadline_ms": float(deadline_ms) if deadline_ms is not None else None,
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "lock_acquired_at": None,
            "feedback_started_at": None,
            "feedback_done_at": None,
            "fdm_started_at": None,
            "fdm_done_at": None,
            "done_at": None,
            "feedback_committed": False,
            "feedback_result": None,
            "fdm_cancel_requested": False,
            "deadline_missed": False,
            "action": None,
            "error": None,
        }

    def _job_elapsed_ms(self, job):
        end_time = job.get("done_at") or time.perf_counter()
        return (end_time - job["created_at"]) * 1000.0

    def _job_deadline_missed(self, job):
        deadline_ms = job.get("deadline_ms", None)
        return deadline_ms is not None and self._job_elapsed_ms(job) > deadline_ms

    def _set_job_status(self, job, status):
        job["status"] = status
        job["updated_at"] = time.perf_counter()
        if status == "deadline_missed":
            job["deadline_missed"] = True

    def _public_job_status(self, job):
        out = {
            "status": job.get("status"),
            "prefetch_round_id": job.get("prefetch_round_id"),
            "cache_epoch": job.get("cache_epoch"),
            "episode_id": job.get("episode_id"),
            "feedback_round_id": job.get("feedback_round_id"),
            "feedback_committed": job.get("feedback_committed", False),
            "deadline_ms": job.get("deadline_ms"),
            "elapsed_ms": self._job_elapsed_ms(job),
            "deadline_missed": job.get("deadline_missed", False) or self._job_deadline_missed(job),
            "fdm_cancel_requested": job.get("fdm_cancel_requested", False),
        }
        feedback_result = job.get("feedback_result") or {}
        for key in (
            "frame_st_id_before",
            "frame_st_id_after",
            "latent_F",
            "action_F",
            "feedback_id",
        ):
            if key in feedback_result:
                out[f"feedback_{key}"] = feedback_result[key]
        fdm_result = job.get("fdm_result") or {}
        fdm_timing = fdm_result.get("timing") or {}
        out["deadline_met"] = not out.get("deadline_missed", False)
        if job.get("started_at") is not None:
            out["server_executor_wait"] = max(0.0, job["started_at"] - job["created_at"])
        if job.get("lock_acquired_at") is not None and job.get("started_at") is not None:
            out["server_lock_wait"] = max(0.0, job["lock_acquired_at"] - job["started_at"])
        if job.get("lock_acquired_at") is not None:
            out["server_total_wait_before_gpu"] = max(0.0, job["lock_acquired_at"] - job["created_at"])
            out["server_queue_wait"] = out["server_total_wait_before_gpu"]
        elif job.get("started_at") is not None:
            out["server_queue_wait"] = out["server_executor_wait"]
        if job.get("feedback_started_at") is not None and job.get("feedback_done_at") is not None:
            out["T_feedback_kv_cache"] = max(0.0, job["feedback_done_at"] - job["feedback_started_at"])
        feedback_timing = feedback_result.get("timing") or {}
        if "T_total_compute_kv_cache" in feedback_timing:
            out["T_feedback_kv_cache"] = feedback_timing["T_total_compute_kv_cache"]
        if job.get("fdm_started_at") is not None and job.get("fdm_done_at") is not None:
            out["T_fdm_prefetch"] = max(0.0, job["fdm_done_at"] - job["fdm_started_at"])
        for key in ("fdm_context_frame_st_id", "spec_cache_source"):
            if key in fdm_result:
                out[key] = fdm_result[key]
        for key in ("T_predict_next_video", "T_predict_next_action"):
            if key in fdm_timing:
                out[key] = fdm_timing[key]
        if job.get("error") is not None:
            out["error"] = job["error"]
        return out

    def _record_latest_real_feedback(
        self,
        obs,
        *,
        executed_action,
        frame_st_id_before,
        frame_st_id_after,
        obs_fingerprint,
        action_fingerprint,
        active_context_cache_ids,
    ):
        self._latest_real_feedback = {
            "obs_fingerprint": obs_fingerprint,
            "action_fingerprint": action_fingerprint,
            "frame_st_id_before": int(frame_st_id_before),
            "frame_st_id_after": int(frame_st_id_after),
            "round_id": obs.get("feedback_round_id",
                                obs.get("round_id", obs.get("prefetch_round_id", None))),
            "obs_step_metadata": self._obs_step_metadata(obs),
            "state_shape": tuple(np.asarray(executed_action).shape),
            "active_context_cache_ids": list(active_context_cache_ids),
            "recorded_at": time.perf_counter(),
        }
        logger.info(
            "Latest real feedback recorded: round_id=%s frame_st_id_before=%s "
            "frame_st_id_after=%s obs_fingerprint=%s action_fingerprint=%s "
            "obs_step_metadata=%s state_shape=%s active_context_cache_ids=%s",
            self._latest_real_feedback["round_id"],
            self._latest_real_feedback["frame_st_id_before"],
            self._latest_real_feedback["frame_st_id_after"],
            self._latest_real_feedback["obs_fingerprint"],
            self._latest_real_feedback["action_fingerprint"],
            self._latest_real_feedback["obs_step_metadata"],
            self._latest_real_feedback["state_shape"],
            self._latest_real_feedback["active_context_cache_ids"],
        )

    def _validate_prefetch_latest_feedback(self, obs, *, context_frame_st_id):
        latest = self._latest_real_feedback
        round_id = obs.get("prefetch_round_id", None)
        if round_id is None:
            raise ValueError("FDM prefetch requires prefetch_round_id for ordering checks.")
        if latest is None:
            raise RuntimeError(
                "FDM prefetch requires a successful compute_kv_cache first, "
                "so it can be anchored to the latest real feedback."
            )

        requested_base_frame = obs.get("prefetch_base_frame_st_id", None)
        if requested_base_frame is None:
            raise ValueError(
                "FDM prefetch requires prefetch_base_frame_st_id. Pass the "
                "frame_st_id_after reported by the latest compute_kv_cache."
            )
        requested_base_frame = int(requested_base_frame)
        if requested_base_frame != int(latest["frame_st_id_after"]):
            raise RuntimeError(
                "FDM prefetch base frame mismatch: "
                f"prefetch_base_frame_st_id={requested_base_frame}, "
                f"latest_real_feedback_frame_st_id_after={latest['frame_st_id_after']}."
            )
        if int(context_frame_st_id) != int(latest["frame_st_id_after"]):
            raise RuntimeError(
                "FDM prefetch main-cache watermark mismatch: "
                f"context_frame_st_id={context_frame_st_id}, "
                f"latest_real_feedback_frame_st_id_after={latest['frame_st_id_after']}."
            )

        obs_fingerprint = self._fingerprint_obs(obs)
        if obs_fingerprint != latest["obs_fingerprint"]:
            raise RuntimeError(
                "FDM prefetch obs does not match the latest real feedback obs: "
                f"prefetch_obs_fingerprint={obs_fingerprint}, "
                f"latest_obs_fingerprint={latest['obs_fingerprint']}."
            )

        based_on_round_id = obs.get("based_on_feedback_round_id", None)
        if based_on_round_id is not None and latest["round_id"] is not None:
            if based_on_round_id != latest["round_id"]:
                raise RuntimeError(
                    "FDM prefetch feedback round mismatch: "
                    f"based_on_feedback_round_id={based_on_round_id}, "
                    f"latest_feedback_round_id={latest['round_id']}."
                )

        prefetch_metadata = self._obs_step_metadata(obs)
        latest_metadata = latest["obs_step_metadata"]
        for key in ("timestamp", "frame_index", "episode_index", "index",
                    "step", "obs_step", "feedback_step"):
            if key in prefetch_metadata and key in latest_metadata:
                if prefetch_metadata[key] != latest_metadata[key]:
                    raise RuntimeError(
                        "FDM prefetch obs metadata mismatch for "
                        f"{key}: prefetch={prefetch_metadata[key]}, "
                        f"latest_feedback={latest_metadata[key]}."
                    )

        if self._last_prefetch_round_id_started is not None:
            try:
                if int(round_id) <= int(self._last_prefetch_round_id_started):
                    raise RuntimeError(
                        "FDM prefetch_round_id must be strictly increasing: "
                        f"round_id={round_id}, "
                        f"last_started={self._last_prefetch_round_id_started}."
                    )
            except (TypeError, ValueError):
                if round_id == self._last_prefetch_round_id_started:
                    raise RuntimeError(
                        "FDM prefetch_round_id must not repeat: "
                        f"round_id={round_id}."
                    )

        logger.info(
            "FDM prefetch latest-feedback validation passed: "
            "prefetch_round_id=%s based_on_feedback_round_id=%s "
            "prefetch_base_frame_st_id=%s latest_frame_st_id_after=%s "
            "obs_fingerprint=%s obs_step_metadata=%s",
            round_id,
            based_on_round_id,
            requested_base_frame,
            latest["frame_st_id_after"],
            obs_fingerprint,
            prefetch_metadata,
        )
        self._last_prefetch_round_id_started = round_id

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
        self._cache_epoch += 1
        self._latest_real_feedback = None
        self._last_prefetch_round_id_started = None
        self._committed_feedback_results.clear()
        with self._fdm_state_lock:
            for job in self._fdm_jobs.values():
                job['fdm_cancel_requested'] = True
                self._set_job_status(job, 'cancelled_by_reset')
            self._fdm_jobs.clear()
            self._fdm_futures.clear()
            self._fdm_future = None
            self._fdm_round_id = None
        #### clean vae and transformer cache
        self.transformer.clear_cache(self.cache_name)
        self.transformer.clear_cache(self.temp_cache_name)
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
        self.transformer.create_empty_cache(self.temp_cache_name,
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

    def _infer(
        self,
        obs,
        frame_st_id=0,
        cache_name=None,
        save_outputs=True,
        should_abort_fn=None,
        timing=None,
        num_inference_steps=None,
        action_num_inference_steps=None,
        video_exec_step=None,
    ):
        cache_name = cache_name or self.cache_name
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

        video_inference_step = (
            self.job_config.num_inference_steps
            if num_inference_steps is None
            else int(num_inference_steps)
        )
        action_inference_step = (
            self.job_config.action_num_inference_steps
            if action_num_inference_steps is None
            else int(action_num_inference_steps)
        )
        video_step = self.job_config.video_exec_step if video_exec_step is None else int(video_exec_step)
        if timing is not None:
            timing['num_inference_steps'] = int(video_inference_step)
            timing['action_num_inference_steps'] = int(action_inference_step)
            timing['video_exec_step'] = int(video_step)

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
            video_loop_t0 = time.perf_counter()
            # 1. Video Generation Loop
            for i, t in enumerate(tqdm(timesteps, disable=getattr(self.job_config, "disable_tqdm", False))):
                if should_abort_fn is not None and should_abort_fn():
                    raise RuntimeError("FDM inference aborted before video step.")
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
                    cache_name=cache_name,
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

            if timing is not None:
                timing['T_predict_next_video'] = time.perf_counter() - video_loop_t0
            action_loop_t0 = time.perf_counter()
            for i, t in enumerate(tqdm(action_timesteps, disable=getattr(self.job_config, "disable_tqdm", False))):
                if should_abort_fn is not None and should_abort_fn():
                    raise RuntimeError("FDM inference aborted before action step.")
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
                    cache_name=cache_name,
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

            if timing is not None:
                timing['T_predict_next_action'] = time.perf_counter() - action_loop_t0

        actions[:, ~self.action_mask] *= 0

        if save_outputs and not getattr(self.job_config, "disable_async_save", False):
            save_async(latents, os.path.join(self.exp_save_root, f'latents_{frame_st_id}.pt'))
            save_async(actions, os.path.join(self.exp_save_root, f'actions_{frame_st_id}.pt'))

        actions = self.postprocess_action(actions)
        torch.cuda.empty_cache()
        return actions, latents

    def _compute_kv_cache(
        self,
        obs,
        *,
        expected_frame_st_id_before=None,
        feedback_id=None,
        cache_epoch=None,
        episode_id=None,
        feedback_round_id=None,
    ):
        total_t0 = time.perf_counter()
        timing = {
            'T_kv_wait_gpu': 0.0,
            'T_encode_obs': 0.0,
            'T_encode_obs_vae': 0.0,
            'T_prepare_tokens': 0.0,
            'T_formal_kv_forward': 0.0,
            'T_append_action_token': 0.0,
            'T_cuda_synchronize': 0.0,
            'T_total_compute_kv_cache': 0.0,
        }

        if feedback_id is not None and feedback_id in self._committed_feedback_results:
            result = self._committed_feedback_results[feedback_id]
            logger.info(
                "Duplicate feedback detected; reusing committed result: "
                "feedback_id=%s frame_st_id_before=%s frame_st_id_after=%s",
                feedback_id,
                result.get('frame_st_id_before'),
                result.get('frame_st_id_after'),
            )
            return result

        if expected_frame_st_id_before is not None:
            expected_frame_st_id_before = int(expected_frame_st_id_before)
            if int(self.frame_st_id) != expected_frame_st_id_before:
                raise RuntimeError(
                    "Out-of-order feedback rejected: "
                    f"expected_frame_st_id_before={expected_frame_st_id_before}, "
                    f"current_frame_st_id={self.frame_st_id}, "
                    f"feedback_id={feedback_id}."
                )

        def _sync_cuda():
            if torch.cuda.is_available():
                sync_t0 = time.perf_counter()
                torch.cuda.synchronize()
                timing['T_cuda_synchronize'] += time.perf_counter() - sync_t0

        def _time_cpu(name, fn):
            stage_t0 = time.perf_counter()
            out = fn()
            timing[name] += time.perf_counter() - stage_t0
            return out

        def _time_gpu(name, fn):
            wait_t0 = time.perf_counter()
            _sync_cuda()
            timing['T_kv_wait_gpu'] += time.perf_counter() - wait_t0
            stage_t0 = time.perf_counter()
            out = fn()
            _sync_cuda()
            timing[name] += time.perf_counter() - stage_t0
            return out

        obs_payload = obs.get("obs", [])
        obs_len = len(obs_payload) if isinstance(obs_payload, list) else 1
        executed_action = obs.get('executed_action', obs.get('state', None))
        if executed_action is None:
            raise ValueError("compute_kv_cache requires executed_action or state.")
        state_shape = tuple(np.asarray(executed_action).shape)
        frame_st_id_before = int(self.frame_st_id)
        obs_fingerprint = self._fingerprint_obs(obs)
        action_fingerprint = self._fingerprint_action(executed_action)
        logger.info(
            "FDM/KV input contract: obs_len=%s state_shape=%s "
            "frame_st_id_before=%s expected_frame_st_id_before=%s "
            "cache_epoch=%s episode_id=%s feedback_round_id=%s "
            "feedback_id=%s obs_fingerprint=%s action_fingerprint=%s "
            "obs_step_metadata=%s",
            obs_len,
            state_shape,
            frame_st_id_before,
            expected_frame_st_id_before,
            cache_epoch,
            episode_id,
            feedback_round_id,
            feedback_id,
            obs_fingerprint,
            action_fingerprint,
            self._obs_step_metadata(obs),
        )

        _time_cpu('T_prepare_tokens', lambda: self.transformer.clear_pred_cache(self.cache_name))
        if not getattr(self.job_config, "disable_async_save", False):
            _time_cpu('T_prepare_tokens', lambda: save_async(obs['obs'], os.path.join(self.exp_save_root, f'obs_data_{self.frame_st_id}.pt')))

        latent_model_input = _time_gpu('T_encode_obs', lambda: self._encode_obs(obs))
        timing['T_encode_obs_vae'] = timing['T_encode_obs']
        if self.frame_st_id == 0:
            latent_model_input = _time_cpu(
                'T_prepare_tokens',
                lambda: torch.cat([self.init_latent, latent_model_input], dim=2)
                if latent_model_input is not None else self.init_latent,
            )

        action_model_input = _time_cpu('T_prepare_tokens', lambda: self.preprocess_action(executed_action))
        action_model_input = _time_cpu('T_prepare_tokens', lambda: action_model_input.to(latent_model_input))
        latent_F = int(latent_model_input.shape[2])
        action_F = int(action_model_input.shape[2])
        logger.info(
            "FDM/KV encoded contract: latent_model_input.shape=%s "
            "action_model_input.shape=%s latent_F=%s action_F=%s frame_st_id_before=%s",
            tuple(latent_model_input.shape),
            tuple(action_model_input.shape),
            latent_F,
            action_F,
            frame_st_id_before,
        )
        input_dict = _time_cpu(
            'T_prepare_tokens',
            lambda: self._prepare_latent_input(latent_model_input,
                                               action_model_input,
                                               frame_st_id=self.frame_st_id),
        )
        active_context_ids_before = self._cache_valid_id_set(self.cache_name)

        with torch.no_grad():
            _time_gpu(
                'T_formal_kv_forward',
                lambda: self.transformer(
                    self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                    update_cache=2,
                    cache_name=self.cache_name,
                    action_mode=False,
                ),
            )

            _time_gpu(
                'T_append_action_token',
                lambda: self.transformer(
                    self._repeat_input_for_cfg(input_dict['action_res_lst']),
                    update_cache=2,
                    cache_name=self.cache_name,
                    action_mode=True,
                ),
            )

        active_context_ids_after = self._cache_valid_id_set(self.cache_name)
        active_context_cache_ids = sorted(active_context_ids_after - active_context_ids_before)
        if not active_context_cache_ids:
            raise RuntimeError("compute_kv_cache did not append any active-context cache ids.")

        _time_gpu('T_kv_wait_gpu', lambda: torch.cuda.empty_cache() if torch.cuda.is_available() else None)
        frame_st_id_after = frame_st_id_before + latent_F
        self.frame_st_id = frame_st_id_after
        self._record_latest_real_feedback(
            obs,
            executed_action=executed_action,
            frame_st_id_before=frame_st_id_before,
            frame_st_id_after=frame_st_id_after,
            obs_fingerprint=obs_fingerprint,
            action_fingerprint=action_fingerprint,
            active_context_cache_ids=active_context_cache_ids,
        )
        if getattr(self.job_config, "fdm_async_cache_mode", None) == "active_context":
            self._keep_only_cache_ids(self.cache_name, active_context_cache_ids)
            self._log_cache_debug_summary("after prune active_context(pos)", self.cache_name)
        timing['T_total_compute_kv_cache'] = time.perf_counter() - total_t0
        result = {
            'feedback_id': feedback_id,
            'cache_epoch': cache_epoch,
            'episode_id': episode_id,
            'feedback_round_id': feedback_round_id,
            'frame_st_id_before': frame_st_id_before,
            'frame_st_id_after': frame_st_id_after,
            'latent_F': latent_F,
            'action_F': action_F,
            'obs_fingerprint': obs_fingerprint,
            'action_fingerprint': action_fingerprint,
            'state_shape': state_shape,
            'latent_shape': tuple(latent_model_input.shape),
            'action_shape': tuple(action_model_input.shape),
            'active_context_cache_ids': list(active_context_cache_ids),
            'timing': dict(timing),
        }
        if feedback_id is not None:
            self._committed_feedback_results[feedback_id] = result
        self._log_cache_debug_summary("after compute_kv_cache(pos)", self.cache_name)
        logger.info(
            "[server round %s] compute_kv_cache "
            "T_kv_wait_gpu=%.4fs T_encode_obs=%.4fs T_encode_obs_vae=%.4fs "
            "T_prepare_tokens=%.4fs T_formal_kv_forward=%.4fs "
            "T_append_action_token=%.4fs T_cuda_synchronize=%.4fs "
            "T_total_compute_kv_cache=%.4fs obs_len=%s state_shape=%s "
            "latent_shape=%s action_shape=%s frame_st_id_before=%s frame_st_id_after=%s "
            "feedback_id=%s",
            obs.get('prefetch_round_id', 'na'),
            timing['T_kv_wait_gpu'],
            timing['T_encode_obs'],
            timing['T_encode_obs_vae'],
            timing['T_prepare_tokens'],
            timing['T_formal_kv_forward'],
            timing['T_append_action_token'],
            timing['T_cuda_synchronize'],
            timing['T_total_compute_kv_cache'],
            obs_len,
            state_shape,
            tuple(latent_model_input.shape),
            tuple(action_model_input.shape),
            frame_st_id_before,
            frame_st_id_after,
            feedback_id,
        )
        return result

    def _cache_debug_summary(self, cache_name):
        summaries = []
        for block_i, block in enumerate(self.transformer.blocks[:1]):
            attn_caches = getattr(block.attn1, 'attn_caches', None)
            if attn_caches is None or cache_name not in attn_caches or attn_caches[cache_name] is None:
                summaries.append({
                    "block": block_i,
                    "cache_name": cache_name,
                    "valid_tokens": None,
                    "pred_tokens": None,
                    "id_min": None,
                    "id_max": None,
                })
                continue
            cache = attn_caches[cache_name]
            mask = cache["mask"].bool()
            summaries.append({
                "block": block_i,
                "cache_name": cache_name,
                "valid_tokens": int(mask.sum().item()),
                "pred_tokens": int(cache["is_pred"][mask].sum().item()) if mask.any() else 0,
                "id_min": int(cache["id"][mask].min().item()) if mask.any() else None,
                "id_max": int(cache["id"][mask].max().item()) if mask.any() else None,
            })
        return summaries

    def _log_cache_debug_summary(self, label, cache_name):
        try:
            logger.info("CACHE DEBUG %s cache=%s summary=%s", label, cache_name, self._cache_debug_summary(cache_name))
        except Exception:
            logger.exception("CACHE DEBUG failed for %s cache=%s", label, cache_name)

    def _cache_valid_id_set(self, cache_name):
        if not self.transformer.blocks:
            return set()
        cache = self.transformer.blocks[0].attn1.attn_caches.get(cache_name)
        if cache is None:
            return set()
        mask = cache["mask"].bool()
        if not mask.any():
            return set()
        return set(int(v) for v in cache["id"][mask].detach().cpu().tolist())

    def _copy_cache_ids(self, src_cache_name, dst_cache_name, cache_ids):
        cache_ids = [int(v) for v in cache_ids]
        if not cache_ids:
            raise ValueError("_copy_cache_ids requires non-empty cache_ids.")
        copied_tokens = None
        for block in self.transformer.blocks:
            attn_caches = getattr(block.attn1, 'attn_caches', None)
            if attn_caches is None:
                continue
            src = attn_caches.get(src_cache_name)
            dst = attn_caches.get(dst_cache_name)
            if src is None or dst is None:
                continue
            id_mask = torch.zeros_like(src["mask"], dtype=torch.bool)
            for cache_id in cache_ids:
                id_mask |= src["id"].eq(cache_id)
            selected = src["mask"].bool() & id_mask
            if copied_tokens is None:
                copied_tokens = int(selected.sum().item())
            if not selected.any():
                continue
            for key in ('k', 'v'):
                if key in src and key in dst:
                    dst[key][:, selected] = src[key][:, selected]
            for key in ('id', 'mask', 'is_pred'):
                if key in src and key in dst:
                    dst[key][selected] = src[key][selected]
        if copied_tokens is None:
            copied_tokens = 0
        if copied_tokens == 0:
            raise RuntimeError(
                "No active-context cache tokens copied: "
                f"src_cache={src_cache_name}, dst_cache={dst_cache_name}, cache_ids={cache_ids}."
            )
        return copied_tokens

    def _clear_cache_slots(self, cache_name):
        for block in self.transformer.blocks:
            attn_caches = getattr(block.attn1, 'attn_caches', None)
            if attn_caches is None or cache_name not in attn_caches:
                continue
            cache = attn_caches[cache_name]
            if cache is None:
                continue
            cache['mask'].zero_()
            cache['is_pred'].zero_()
            cache['id'].fill_(-1)

    def _keep_only_cache_ids(self, cache_name, keep_ids):
        keep_ids = {int(v) for v in keep_ids}
        if not keep_ids:
            raise ValueError("_keep_only_cache_ids requires non-empty keep_ids.")
        dropped_tokens = 0
        kept_tokens = None
        for block in self.transformer.blocks:
            attn_caches = getattr(block.attn1, 'attn_caches', None)
            if attn_caches is None or cache_name not in attn_caches:
                continue
            cache = attn_caches[cache_name]
            if cache is None:
                continue
            mask = cache['mask'].bool()
            keep_mask = torch.zeros_like(mask, dtype=torch.bool)
            for cache_id in keep_ids:
                keep_mask |= cache['id'].eq(cache_id)
            drop_mask = mask & ~keep_mask
            if kept_tokens is None:
                kept_tokens = int((mask & keep_mask).sum().item())
            dropped_tokens += int(drop_mask.sum().item())
            if drop_mask.any():
                cache['mask'][drop_mask] = False
                cache['is_pred'][drop_mask] = False
                cache['id'][drop_mask] = -1
        logger.info(
            "Pruned cache %s to active_context ids=%s kept_tokens=%s dropped_tokens=%s",
            cache_name,
            sorted(keep_ids),
            0 if kept_tokens is None else kept_tokens,
            dropped_tokens,
        )

    def _append_action_to_cache(self, action, *, cache_name, frame_st_id, log_prefix):
        action_model_input = self.preprocess_action(action)
        action_device_ref = next(self.transformer.parameters())
        action_model_input = action_model_input.to(device=action_device_ref.device, dtype=self.dtype)
        logger.info(
            "%s append action: cache_name=%s action_shape=%s action_F=%s frame_st_id=%s",
            log_prefix,
            cache_name,
            tuple(action_model_input.shape),
            int(action_model_input.shape[2]),
            frame_st_id,
        )
        input_dict = self._prepare_latent_input(
            None,
            action_model_input,
            frame_st_id=frame_st_id,
        )
        with torch.no_grad():
            self.transformer(
                self._repeat_input_for_cfg(input_dict['action_res_lst']),
                update_cache=2,
                cache_name=cache_name,
                action_mode=True,
            )
        return int(action_model_input.shape[2])

    def _append_obs_action_to_cache(self, obs, action, *, cache_name, frame_st_id, log_prefix):
        latent_model_input = self._encode_obs(obs)
        action_model_input = self.preprocess_action(action)
        action_model_input = action_model_input.to(latent_model_input)
        logger.info(
            "%s append context: cache_name=%s latent_shape=%s action_shape=%s latent_F=%s action_F=%s frame_st_id=%s",
            log_prefix,
            cache_name,
            tuple(latent_model_input.shape),
            tuple(action_model_input.shape),
            int(latent_model_input.shape[2]),
            int(action_model_input.shape[2]),
            frame_st_id,
        )
        input_dict = self._prepare_latent_input(
            latent_model_input,
            action_model_input,
            frame_st_id=frame_st_id,
        )
        with torch.no_grad():
            self.transformer(
                self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                update_cache=2,
                cache_name=cache_name,
                action_mode=False,
            )
            self.transformer(
                self._repeat_input_for_cfg(input_dict['action_res_lst']),
                update_cache=2,
                cache_name=cache_name,
                action_mode=True,
            )
        return int(latent_model_input.shape[2]), int(action_model_input.shape[2])

    def _make_feedback_request(self, obs):
        feedback_obs = self._require_job_field(obs, "feedback_obs")
        feedback_action = self._require_job_field(obs, "feedback_executed_action")
        feedback_req = dict(obs)
        feedback_req["obs"] = feedback_obs
        feedback_req["executed_action"] = feedback_action
        feedback_req["state"] = feedback_action
        feedback_req["round_id"] = obs.get("feedback_round_id")
        feedback_req["cache_epoch"] = obs.get("cache_epoch")
        feedback_req["episode_id"] = obs.get("episode_id")
        feedback_req["expected_frame_st_id_before"] = obs.get("expected_frame_st_id_before")
        return feedback_req

    def _should_abort_fdm_job(self, job):
        if job.get("cache_epoch") != self._cache_epoch:
            return True
        if job.get("fdm_cancel_requested", False):
            return True
        if self._job_deadline_missed(job):
            job["deadline_missed"] = True
            return True
        return False

    def _run_fdm_prefetch_locked(
        self,
        *,
        round_id,
        fdm_obs_history,
        current_action,
        base_frame_st_id,
        active_context_cache_ids,
        active_context_frame_st_id,
        job=None,
    ):
        if self._should_abort_fdm_job(job) if job is not None else False:
            raise RuntimeError("FDM prefetch skipped before speculative cache build.")
        self._clear_cache_slots(self.temp_cache_name)
        self._log_cache_debug_summary("after clear pos_fdm_tmp before active_context", self.temp_cache_name)
        temp_obs = dict(fdm_obs_history)
        temp_obs['state'] = current_action
        try:
            logger.info(
                "Speculative FDM start: round_id=%s spec_cache_source=active_context_selective_copy "
                "src_cache=%s temp_cache=%s cache_epoch=%s active_context_frame_st_id=%s "
                "base_frame_st_id=%s active_context_cache_ids=%s current_action_shape=%s",
                round_id,
                self.cache_name,
                self.temp_cache_name,
                self._cache_epoch,
                active_context_frame_st_id,
                base_frame_st_id,
                active_context_cache_ids,
                tuple(np.asarray(current_action).shape),
            )
            active_context_tokens = self._copy_cache_ids(
                self.cache_name,
                self.temp_cache_name,
                active_context_cache_ids,
            )
            self._log_cache_debug_summary("after active_context selective_copy(pos_fdm_tmp)", self.temp_cache_name)
            action_F = self._append_action_to_cache(
                current_action,
                cache_name=self.temp_cache_name,
                frame_st_id=base_frame_st_id,
                log_prefix="Speculative Ctmp current_action",
            )
            self._log_cache_debug_summary("after append current_action(pos_fdm_tmp)", self.temp_cache_name)
            predict_frame_st_id = int(base_frame_st_id) + action_F
            logger.info(
                "Speculative FDM predict: round_id=%s active_context_frame_st_id=%s "
                "base_frame_st_id=%s predict_frame_st_id=%s inherited_main_cache=False "
                "active_context_tokens=%s action_F=%s temp_cache=%s",
                round_id,
                active_context_frame_st_id,
                base_frame_st_id,
                predict_frame_st_id,
                active_context_tokens,
                action_F,
                self.temp_cache_name,
            )
            if self._should_abort_fdm_job(job) if job is not None else False:
                raise RuntimeError("FDM prefetch skipped before prediction due to cancel/deadline/reset.")
            fdm_timing = {}
            action, z_fdm = self._infer(
                temp_obs,
                frame_st_id=predict_frame_st_id,
                cache_name=self.temp_cache_name,
                save_outputs=False,
                should_abort_fn=(lambda: self._should_abort_fdm_job(job)) if job is not None else None,
                timing=fdm_timing,
                num_inference_steps=getattr(self.job_config, "fdm_num_inference_steps", None),
                action_num_inference_steps=getattr(self.job_config, "fdm_action_num_inference_steps", None),
                video_exec_step=getattr(self.job_config, "fdm_video_exec_step", None),
            )
            self._log_cache_debug_summary("after FDM infer(pos_fdm_tmp)", self.temp_cache_name)
            logger.info(
                "Speculative FDM done: round_id=%s z_fdm_shape=%s "
                "next_action_shape=%s main_cache_frame_st_id=%s temp_cache=%s",
                round_id,
                tuple(z_fdm.shape),
                tuple(action.shape),
                self.frame_st_id,
                self.temp_cache_name,
            )
            return {
                "action": action,
                "z_fdm_shape": tuple(z_fdm.shape),
                "next_action_shape": tuple(action.shape),
                "base_frame_st_id": int(base_frame_st_id),
                "predict_frame_st_id": int(predict_frame_st_id),
                "active_context_tokens": int(active_context_tokens),
                "active_context_cache_ids": list(active_context_cache_ids),
                "action_F": int(action_F),
                "spec_cache_source": "active_context_selective_copy",
                "fdm_context_frame_st_id": int(active_context_frame_st_id),
                "fdm_base_frame_st_id": int(base_frame_st_id),
                "timing": dict(fdm_timing),
            }

        finally:
            self._clear_cache_slots(self.temp_cache_name)
            self._log_cache_debug_summary("after clear pos_fdm_tmp", self.temp_cache_name)
            logger.info("Speculative Ctmp discarded: round_id=%s cache=%s", round_id, self.temp_cache_name)

    def _run_feedback_and_fdm_prefetch_job(self, round_id, obs):
        with self._fdm_state_lock:
            job = self._fdm_jobs.get(round_id)
        if job is None:
            return None
        job["started_at"] = time.perf_counter()
        try:
            with self._infer_lock:
                job["lock_acquired_at"] = time.perf_counter()
                if job.get("cache_epoch") != self._cache_epoch:
                    self._set_job_status(job, "cancelled_by_reset")
                    return self._public_job_status(job)

                feedback_req = self._make_feedback_request(obs)
                feedback_obs_fp = self._fingerprint_obs(feedback_req)
                feedback_action_fp = self._fingerprint_action(feedback_req["executed_action"])
                feedback_id = self._make_feedback_id(
                    cache_epoch=job["cache_epoch"],
                    episode_id=job["episode_id"],
                    feedback_round_id=job["feedback_round_id"],
                    expected_frame_st_id_before=job["expected_frame_st_id_before"],
                    obs_fingerprint=feedback_obs_fp,
                    action_fingerprint=feedback_action_fp,
                )

                self._set_job_status(job, "running_feedback")
                job["feedback_started_at"] = time.perf_counter()
                feedback_result = self._compute_kv_cache(
                    feedback_req,
                    expected_frame_st_id_before=job["expected_frame_st_id_before"],
                    feedback_id=feedback_id,
                    cache_epoch=job["cache_epoch"],
                    episode_id=job["episode_id"],
                    feedback_round_id=job["feedback_round_id"],
                )
                job["feedback_done_at"] = time.perf_counter()
                job["feedback_committed"] = True
                job["feedback_result"] = feedback_result
                self._set_job_status(job, "feedback_committed")

                if int(self.frame_st_id) != int(feedback_result["frame_st_id_after"]):
                    raise RuntimeError(
                        "Committed feedback result is stale for FDM: "
                        f"main_frame_st_id={self.frame_st_id}, "
                        f"feedback_frame_st_id_after={feedback_result['frame_st_id_after']}."
                    )

                if self._should_abort_fdm_job(job):
                    self._set_job_status(job, "deadline_missed" if job.get("deadline_missed") else "fdm_cancelled")
                    job["done_at"] = time.perf_counter()
                    return self._public_job_status(job)

                fdm_obs_history = self._require_job_field(obs, "fdm_obs_history")
                current_action = self._require_job_field(obs, "current_action")
                fdm_req = dict(obs)
                fdm_req["obs"] = fdm_obs_history
                fdm_req["prefetch_base_frame_st_id"] = feedback_result["frame_st_id_after"]
                fdm_req["based_on_feedback_round_id"] = job["feedback_round_id"]
                fdm_req["cache_epoch"] = job["cache_epoch"]
                fdm_req["episode_id"] = job["episode_id"]

                fdm_obs_fp = self._fingerprint_obs(fdm_req)
                if fdm_obs_fp != feedback_result["obs_fingerprint"]:
                    raise RuntimeError(
                        "fdm_obs_history must match committed feedback_obs for active_context_selective_copy speculative mode: "
                        f"fdm_obs_fingerprint={fdm_obs_fp}, "
                        f"feedback_obs_fingerprint={feedback_result['obs_fingerprint']}."
                    )

                self._set_job_status(job, "running_fdm")
                job["fdm_started_at"] = time.perf_counter()
                fdm_result = self._run_fdm_prefetch_locked(
                    round_id=round_id,
                    fdm_obs_history=fdm_req,
                    current_action=current_action,
                    base_frame_st_id=feedback_result["frame_st_id_after"],
                    active_context_cache_ids=feedback_result["active_context_cache_ids"],
                    active_context_frame_st_id=feedback_result["frame_st_id_before"],
                    job=job,
                )
                job["fdm_done_at"] = time.perf_counter()
                job["action"] = fdm_result["action"]
                job["fdm_result"] = {k: v for k, v in fdm_result.items() if k != "action"}
                if self._job_deadline_missed(job):
                    self._set_job_status(job, "deadline_missed")
                else:
                    self._set_job_status(job, "ready")
                job["done_at"] = time.perf_counter()
                return self._public_job_status(job)
        except Exception as exc:
            logger.exception("feedback/FDM prefetch job failed: round_id=%s", round_id)
            with self._fdm_state_lock:
                job = self._fdm_jobs.get(round_id, job)
                job["error"] = repr(exc)
                if job.get("feedback_committed") and job.get("fdm_cancel_requested"):
                    self._set_job_status(job, "fdm_cancelled")
                elif job.get("deadline_missed"):
                    self._set_job_status(job, "deadline_missed")
                else:
                    self._set_job_status(job, "error")
                job["done_at"] = time.perf_counter()
            return self._public_job_status(job)

    def _start_feedback_and_fdm_prefetch(self, obs):
        round_id = self._require_job_field(obs, "prefetch_round_id")
        cache_epoch = int(self._require_job_field(obs, "cache_epoch"))
        if cache_epoch != self._cache_epoch:
            raise RuntimeError(
                f"cache_epoch mismatch: request={cache_epoch}, current={self._cache_epoch}."
            )
        # Validate required fields at submit time, before queuing.
        self._require_job_field(obs, "episode_id")
        self._require_job_field(obs, "feedback_round_id")
        self._require_job_field(obs, "expected_frame_st_id_before")
        self._require_job_field(obs, "feedback_obs")
        self._require_job_field(obs, "feedback_executed_action")
        self._require_job_field(obs, "fdm_obs_history")
        self._require_job_field(obs, "current_action")

        with self._fdm_state_lock:
            existing = self._fdm_jobs.get(round_id)
            if existing is not None:
                return self._public_job_status(existing)
            job = self._new_job_state(obs)
            self._fdm_jobs[round_id] = job
            future = self._fdm_executor.submit(self._run_feedback_and_fdm_prefetch_job, round_id, obs)
            self._fdm_futures[round_id] = future
        logger.info(
            "feedback_and_fdm_prefetch queued: round_id=%s cache_epoch=%s "
            "episode_id=%s feedback_round_id=%s expected_frame_st_id_before=%s deadline_ms=%s",
            round_id,
            cache_epoch,
            obs.get("episode_id"),
            obs.get("feedback_round_id"),
            obs.get("expected_frame_st_id_before"),
            obs.get("deadline_ms", None),
        )
        return self._public_job_status(job)

    def _run_fdm_prefetch(self, obs):
        with self._infer_lock:
            logger.info("################# FDM Grounded Prefetch Worker #################")
            round_id = obs.get('prefetch_round_id', None)
            current_action = obs.get('current_action', obs.get('state', None))
            if obs.get('obs') is None or current_action is None:
                raise ValueError("FDM prefetch requires obs history and current_action.")

            context_frame_st_id = self.frame_st_id
            self._validate_prefetch_latest_feedback(
                obs,
                context_frame_st_id=context_frame_st_id,
            )
            latest = self._latest_real_feedback or {}
            active_context_cache_ids = latest.get("active_context_cache_ids", None)
            if not active_context_cache_ids:
                raise ValueError("Legacy FDM prefetch requires latest active_context_cache_ids for selective copy.")
            result = self._run_fdm_prefetch_locked(
                round_id=round_id,
                fdm_obs_history=obs,
                current_action=current_action,
                base_frame_st_id=context_frame_st_id,
                active_context_cache_ids=active_context_cache_ids,
                active_context_frame_st_id=latest.get("frame_st_id_before", context_frame_st_id),
                job=None,
            )
            return result["action"]

    def _start_fdm_prefetch(self, obs):
        obs_payload = obs.get("obs", [])
        obs_len = len(obs_payload) if isinstance(obs_payload, list) else 1
        current_action = obs.get('current_action', obs.get('state', None))
        current_action_shape = tuple(np.asarray(current_action).shape) if current_action is not None else None
        round_id = obs.get('prefetch_round_id', None)
        if round_id is None:
            raise ValueError("start_fdm_prefetch requires prefetch_round_id.")
        logger.info(
            "FDM prefetch request: round_id=%s obs_len=%s current_action_shape=%s frame_st_id=%s",
            round_id,
            obs_len,
            current_action_shape,
            self.frame_st_id,
        )
        with self._fdm_state_lock:
            existing = self._fdm_jobs.get(round_id)
            if existing is not None:
                return self._public_job_status(existing)
            job = {
                "prefetch_round_id": round_id,
                "status": "queued",
                "cache_epoch": self._cache_epoch,
                "episode_id": obs.get("episode_id", "legacy"),
                "feedback_round_id": obs.get("based_on_feedback_round_id", None),
                "expected_frame_st_id_before": obs.get("prefetch_base_frame_st_id", self.frame_st_id),
                "deadline_ms": obs.get("deadline_ms", None),
                "created_at": time.perf_counter(),
                "updated_at": time.perf_counter(),
                "feedback_committed": True,
                "feedback_result": self._latest_real_feedback,
                "fdm_cancel_requested": False,
                "deadline_missed": False,
                "action": None,
                "error": None,
            }
            self._fdm_jobs[round_id] = job
            future = self._fdm_executor.submit(self._run_fdm_prefetch, obs)
            self._fdm_futures[round_id] = future
            self._fdm_round_id = round_id
            self._fdm_future = future
        return self._public_job_status(job)

    def _get_fdm_prefetch(self, timeout=None, round_id=None):
        if round_id is None:
            return dict(status='error', error='get_fdm_prefetch requires prefetch_round_id')
        with self._fdm_state_lock:
            job = self._fdm_jobs.get(round_id)
            future = self._fdm_futures.get(round_id)
        if job is None:
            return dict(status='empty', prefetch_round_id=round_id)
        if future is not None:
            try:
                result = future.result(timeout=timeout)
                if result is not None and job.get("action") is None and not isinstance(result, dict):
                    job["action"] = result
                if result is not None and job.get("status") == "queued":
                    self._set_job_status(job, "ready")
            except concurrent.futures.TimeoutError:
                return self._public_job_status(job)
            except Exception as exc:
                logger.exception("FDM prefetch worker failed")
                with self._fdm_state_lock:
                    job["error"] = repr(exc)
                    self._set_job_status(job, "error")
                return self._public_job_status(job)
        out = self._public_job_status(job)
        if job.get("action") is not None and out["status"] in {"ready", "deadline_missed"}:
            out["action"] = job["action"]
        return out

    def _cancel_fdm_prefetch(self, round_id=None):
        if round_id is None:
            return dict(status='error', error='cancel_fdm_prefetch requires prefetch_round_id')
        with self._fdm_state_lock:
            job = self._fdm_jobs.get(round_id)
            if job is None:
                return dict(status='empty', prefetch_round_id=round_id)
            job["fdm_cancel_requested"] = True
            status = job.get("status")
            if status == "queued":
                # Do not cancel the future: queued real feedback must still commit.
                pass
            elif status == "ready":
                pass
            elif status in {"running_feedback", "feedback_committed", "running_fdm"}:
                logger.info("FDM cancel requested: round_id=%s status=%s", round_id, status)
            else:
                logger.info("FDM cancel requested for terminal job: round_id=%s status=%s", round_id, status)
            return self._public_job_status(job)

    @torch.no_grad()
    def infer(self, obs):
        reset = obs.get('reset', False)
        prompt = obs.get('prompt', None)
        compute_kv_cache = obs.get('compute_kv_cache', False)
        feedback_and_fdm_prefetch = obs.get('feedback_and_fdm_prefetch', False)
        start_fdm_prefetch = obs.get('start_fdm_prefetch', False)
        get_fdm_prefetch = obs.get("get_fdm_prefetch", False)
        cancel_fdm_prefetch = obs.get("cancel_fdm_prefetch", False)
        clear_streaming_cache = obs.get("clear_streaming_cache", False)

        if reset:
            logger.info(f"******************* Reset server ******************")
            self._reset(prompt=prompt)
            with self._fdm_state_lock:
                self._fdm_future = None
                self._fdm_round_id = None
                self._last_prefetch_round_id_started = None
            return dict(status='reset', cache_epoch=self._cache_epoch, frame_st_id=self.frame_st_id)
        elif compute_kv_cache:
            logger.info(
                f"################# Compute KV Cache #################")
            with self._infer_lock:
                expected_frame_st_id_before = obs.get('expected_frame_st_id_before', None)
                cache_epoch = obs.get('cache_epoch', self._cache_epoch)
                episode_id = obs.get('episode_id', None)
                feedback_round_id = obs.get('feedback_round_id', obs.get('round_id', None))
                feedback_id = None
                if (expected_frame_st_id_before is not None and episode_id is not None
                        and feedback_round_id is not None):
                    executed_action = obs.get('executed_action', obs.get('state', None))
                    if executed_action is None:
                        raise ValueError("compute_kv_cache requires executed_action or state.")
                    feedback_id = self._make_feedback_id(
                        cache_epoch=cache_epoch,
                        episode_id=episode_id,
                        feedback_round_id=feedback_round_id,
                        expected_frame_st_id_before=expected_frame_st_id_before,
                        obs_fingerprint=self._fingerprint_obs(obs),
                        action_fingerprint=self._fingerprint_action(executed_action),
                    )
                result = self._compute_kv_cache(
                    obs,
                    expected_frame_st_id_before=expected_frame_st_id_before,
                    feedback_id=feedback_id,
                    cache_epoch=cache_epoch,
                    episode_id=episode_id,
                    feedback_round_id=feedback_round_id,
                )
                latest = self._latest_real_feedback or {}
                frame_st_id_after = self.frame_st_id
            return dict(
                status='cache_updated',
                frame_st_id_after=frame_st_id_after,
                cache_epoch=self._cache_epoch,
                latest_feedback_round_id=latest.get('round_id', None),
                latest_feedback_obs_fingerprint=latest.get('obs_fingerprint', None),
                latest_feedback_obs_step_metadata=latest.get('obs_step_metadata', {}),
                feedback_result=result,
            )
        elif feedback_and_fdm_prefetch:
            logger.info(f"################# Feedback + FDM Prefetch #################")
            return self._start_feedback_and_fdm_prefetch(obs)
        elif start_fdm_prefetch:
            logger.info(f"################# Start FDM Prefetch #################")
            return self._start_fdm_prefetch(obs)
        elif get_fdm_prefetch:
            logger.info(f"################# Get FDM Prefetch #################")
            timeout = obs.get("timeout", None)
            return self._get_fdm_prefetch(timeout=timeout, round_id=obs.get('prefetch_round_id', None))
        elif cancel_fdm_prefetch:
            logger.info(f"################# Cancel FDM Prefetch #################")
            return self._cancel_fdm_prefetch(round_id=obs.get('prefetch_round_id', None))
        elif clear_streaming_cache:
            logger.info(f"################# Clear Streaming Cache #################")
            self.streaming_vae.clear_cache()
            if self.streaming_vae_half:
                self.streaming_vae_half.clear_cache()
            return dict(status="cache_cleared")
        else:
            logger.info(f"################# Infer One Chunk #################")
            with self._infer_lock:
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

def run_async_server_mode(model, local_rank, host, port):
    logger.info("Running in FDM ASYNC SERVER mode")
    if local_rank == 0:
        dist_model = DistributedModelWrapper(model, local_rank=local_rank)
        model_server = WebsocketPolicyServer(dist_model, host=host, port=port)
        model_server.serve_forever()

        cmd = torch.tensor(
            -1,
            dtype=torch.int64,
            device='cuda' if torch.cuda.is_available() else 'cpu')
        torch.distributed.broadcast(cmd, src=0)
    else:
        try:
            worker_loop(model, local_rank)
        except KeyboardInterrupt:
            logger.info(f"Rank {local_rank}: Shutting down")

def run(args):    
    
    config = VA_CONFIGS[args.config_name]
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
    if args.num_inference_steps is not None:
        config.num_inference_steps = int(args.num_inference_steps)
    if args.action_num_inference_steps is not None:
        config.action_num_inference_steps = int(args.action_num_inference_steps)
    if args.video_exec_step is not None:
        config.video_exec_step = int(args.video_exec_step)
    config.fdm_num_inference_steps = (
        None if args.fdm_num_inference_steps is None else int(args.fdm_num_inference_steps)
    )
    config.fdm_action_num_inference_steps = (
        None if args.fdm_action_num_inference_steps is None else int(args.fdm_action_num_inference_steps)
    )
    config.fdm_video_exec_step = (
        None if args.fdm_video_exec_step is None else int(args.fdm_video_exec_step)
    )
    if args.frame_chunk_size is not None:
        config.frame_chunk_size = int(args.frame_chunk_size)
        if hasattr(config, "fdm_async_chunk_size"):
            config.fdm_async_chunk_size = int(args.frame_chunk_size)
    if args.attn_window is not None:
        config.attn_window = int(args.attn_window)
    config.disable_async_save = bool(getattr(args, "disable_async_save", False))
    config.disable_tqdm = bool(getattr(args, "disable_tqdm", False))

    _validate_action_config(config)
    for attr_name, subdir, desc in (
        ("vae_path", "vae", "Lingbot VAE path"),
        ("tokenizer_path", "tokenizer", "Lingbot tokenizer path"),
        ("text_encoder_path", "text_encoder", "Lingbot text encoder path"),
        ("transformer_path", "transformer", "Lingbot transformer path"),
    ):
        _require_local_path(_component_path(config, attr_name, subdir), desc)
    logger.info(
        "Lingbot config check: config_name=%s action_dim=%s action_per_frame=%s "
        "frame_chunk_size=%s fdm_async_chunk_size=%s attn_window=%s "
        "used_action_channel_ids_len=%s inverse_used_action_channel_ids_len=%s "
        "infer_mode=%s host=%s port=%s attn_mode=%s obs_cam_keys=%s "
        "used_action_channel_ids=%s model_root=%s transformer_path=%s",
        args.config_name,
        getattr(config, "action_dim", None),
        getattr(config, "action_per_frame", None),
        getattr(config, "frame_chunk_size", None),
        getattr(config, "fdm_async_chunk_size", None),
        getattr(config, "attn_window", None),
        len(getattr(config, "used_action_channel_ids", [])),
        len(getattr(config, "inverse_used_action_channel_ids", [])),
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
        help="config name.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help='(start) port'
    )
    parser.add_argument(
        "--save_root",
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
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--action-num-inference-steps", type=int, default=None)
    parser.add_argument("--video-exec-step", type=int, default=None)
    parser.add_argument("--fdm-num-inference-steps", type=int, default=None)
    parser.add_argument("--fdm-action-num-inference-steps", type=int, default=None)
    parser.add_argument("--fdm-video-exec-step", type=int, default=None)
    parser.add_argument("--frame-chunk-size", type=int, default=None)
    parser.add_argument("--attn-window", type=int, default=None)
    parser.add_argument("--disable-async-save", action="store_true")
    parser.add_argument("--disable-tqdm", action="store_true")
    args = parser.parse_args()
    run(args)
    logger.info("Finish all process!!!!!!!!!!!!")


if __name__ == "__main__":
    init_logger()
    main()
