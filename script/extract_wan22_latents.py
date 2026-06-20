#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

try:
    import av
except ImportError:
    av = None
try:
    import cv2
except ImportError:
    cv2 = None
import torch
import torch.nn.functional as F
from tqdm import tqdm

from diffusers import AutoencoderKLWan
from transformers import T5TokenizerFast, UMT5EncoderModel


def load_vae(vae_path, torch_dtype, torch_device):
    vae = AutoencoderKLWan.from_pretrained(vae_path, torch_dtype=torch_dtype)
    return vae.to(torch_device)


def patchify(x, patch_size):
    if patch_size is None or patch_size == 1:
        return x
    batch_size, channels, frames, height, width = x.shape
    x = x.view(batch_size, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size)
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    return x.view(batch_size, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size)


class WanVAEStreamingWrapper:
    def __init__(self, vae_model):
        self.vae = vae_model
        self.encoder = vae_model.encoder
        self.quant_conv = vae_model.quant_conv
        if hasattr(self.vae, "_cached_conv_counts"):
            self.enc_conv_num = self.vae._cached_conv_counts["encoder"]
        else:
            self.enc_conv_num = sum(1 for m in self.encoder.modules() if m.__class__.__name__ == "WanCausalConv3d")
        self.clear_cache()

    def clear_cache(self):
        self.feat_cache = [None] * self.enc_conv_num

    def encode_chunk(self, x_chunk):
        if hasattr(self.vae.config, "patch_size") and self.vae.config.patch_size is not None:
            x_chunk = patchify(x_chunk, self.vae.config.patch_size)
        feat_idx = [0]
        out = self.encoder(x_chunk, feat_cache=self.feat_cache, feat_idx=feat_idx)
        return self.quant_conv(out)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract Wan2.2 VAE latents for a LeRobot video dataset."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--vae", required=True, type=Path)
    parser.add_argument("--text-encoder", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--fps", default=10, type=int)
    parser.add_argument("--height", default=256, type=int)
    parser.add_argument("--width", default=256, type=int)
    parser.add_argument("--frame-chunk-size", default=2, type=int)
    parser.add_argument("--num-shards", default=1, type=int)
    parser.add_argument("--shard-id", default=0, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-episodes", default=None, type=int)
    parser.add_argument("--episode-start", default=0, type=int)
    parser.add_argument("--camera", action="append", dest="cameras")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_info(dataset):
    with open(dataset / "meta" / "info.json", "r") as f:
        return json.load(f)


def iter_episode_meta(dataset):
    with open(dataset / "meta" / "episodes.jsonl", "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def get_episode_chunk(info, episode_index):
    return episode_index // int(info.get("chunks_size", 1000))


def make_frame_ids(start_frame, end_frame, ori_fps, target_fps):
    stride = max(1, round(float(ori_fps) / float(target_fps)))
    frame_ids = list(range(start_frame, end_frame, stride))
    keep = ((len(frame_ids) - 1) // 4) * 4 + 1
    return frame_ids[:keep]


def read_video_frames(video_path, frame_ids, height, width):
    frames = []
    if av is not None:
        wanted = set(int(v) for v in frame_ids)
        last_frame = max(wanted)
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                if idx > last_frame:
                    break
                if idx not in wanted:
                    continue
                array = frame.to_rgb().to_ndarray()
                tensor = torch.from_numpy(array).permute(2, 0, 1).float()
                frames.append(tensor)
    elif cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        for frame_id in frame_ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(frame).permute(2, 0, 1).float())
        cap.release()
    else:
        raise RuntimeError("Neither PyAV nor OpenCV is available for video decoding")

    if len(frames) != len(frame_ids):
        raise RuntimeError(
            f"Expected {len(frame_ids)} frames from {video_path}, got {len(frames)}"
        )

    video = torch.stack(frames, dim=1)
    video = video.permute(1, 0, 2, 3)
    video = F.interpolate(
        video, size=(height, width), mode="bilinear", align_corners=False
    )
    return video.permute(1, 0, 2, 3).unsqueeze(0)


@torch.no_grad()
def encode_text(text_encoder, tokenizer, text, device, dtype, max_sequence_length=226):
    text_inputs = tokenizer(
        [text],
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    mask = text_inputs.attention_mask.to(device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    prompt_embeds = text_encoder(input_ids, mask).last_hidden_state.to(dtype=dtype)
    if not torch.isfinite(prompt_embeds).all():
        bad_count = prompt_embeds.numel() - int(torch.isfinite(prompt_embeds).sum().item())
        raise RuntimeError(f"Non-finite text encoder output: bad={bad_count} text={text!r}")
    prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
    prompt_embeds = torch.stack(
        [
            torch.cat(
                [u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]
            )
            for u in prompt_embeds
        ],
        dim=0,
    )
    return prompt_embeds[0].cpu().to(torch.bfloat16)


@torch.no_grad()
def encode_video(vae, video, device, dtype):
    video = video.to(device=device, dtype=dtype)
    video = video / 255.0 * 2.0 - 1.0
    posterior = vae.encode(video).latent_dist
    mu = posterior.mean
    latents_mean = torch.tensor(vae.config.latents_mean, device=mu.device)
    latents_std = torch.tensor(vae.config.latents_std, device=mu.device)
    latents_mean = latents_mean.view(1, -1, 1, 1, 1)
    latents_std = latents_std.view(1, -1, 1, 1, 1)
    mu_norm = (mu.float() - latents_mean) / latents_std
    latent = mu_norm[0].permute(1, 2, 3, 0).flatten(0, 2)
    return {
        "latent": latent.cpu().to(torch.bfloat16),
        "latent_num_frames": int(mu_norm.shape[2]),
        "latent_height": int(mu_norm.shape[3]),
        "latent_width": int(mu_norm.shape[4]),
    }


def main():
    args = parse_args()
    info = load_info(args.dataset)
    ori_fps = int(round(float(info["fps"])))
    cameras = args.cameras or [
        key for key, value in info["features"].items() if value.get("dtype") == "video"
    ]
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"dataset={args.dataset}")
    print(f"cameras={cameras}")
    print(f"device={device} dtype={dtype} fps={args.fps} size={args.height}x{args.width} frame_chunk_size={args.frame_chunk_size} shard={args.shard_id}/{args.num_shards}")

    tokenizer = T5TokenizerFast.from_pretrained(args.tokenizer)
    text_encoder = UMT5EncoderModel.from_pretrained(
        args.text_encoder, torch_dtype=dtype
    ).to(device)
    text_encoder.eval()

    vae = load_vae(args.vae, torch_dtype=dtype, torch_device=device)
    vae.eval()
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()

    empty_emb_path = args.dataset / "empty_emb.pt"
    if args.overwrite or not empty_emb_path.exists():
        empty_emb = encode_text(text_encoder, tokenizer, "", device, dtype)
        torch.save(empty_emb, empty_emb_path)
        print(f"saved {empty_emb_path}")

    metas = list(iter_episode_meta(args.dataset))
    metas = [m for m in metas if m["episode_index"] >= args.episode_start]
    if args.max_episodes is not None:
        metas = metas[: args.max_episodes]
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard-id must be in [0, num_shards)")
    metas = [m for m in metas if int(m["episode_index"]) % args.num_shards == args.shard_id]
    print(f"assigned_episodes={len(metas)}")

    for ep in tqdm(metas, desc=f"episodes shard {args.shard_id}/{args.num_shards}"):
        episode_index = int(ep["episode_index"])
        episode_chunk = get_episode_chunk(info, episode_index)
        for action_cfg in ep["action_config"]:
            start_frame = int(action_cfg["start_frame"])
            end_frame = int(action_cfg["end_frame"])
            text = action_cfg.get("action_text") or ep["tasks"][0]
            frame_ids = make_frame_ids(start_frame, end_frame, ori_fps, args.fps)
            if len(frame_ids) < 5:
                raise RuntimeError(f"Too few sampled frames for episode {episode_index}")
            text_emb = encode_text(text_encoder, tokenizer, text, device, dtype)

            for camera in cameras:
                output_dir = (
                    args.dataset
                    / "latents"
                    / f"chunk-{episode_chunk:03d}"
                    / camera
                )
                output_dir.mkdir(parents=True, exist_ok=True)
                output_file = (
                    output_dir
                    / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
                )
                if output_file.exists() and not args.overwrite:
                    continue

                video_path = (
                    args.dataset
                    / "videos"
                    / f"chunk-{episode_chunk:03d}"
                    / camera
                    / f"episode_{episode_index:06d}.mp4"
                )
                video = read_video_frames(video_path, frame_ids, args.height, args.width)
                latent_dict = encode_video(vae, video, device, dtype)
                latent_dict.update(
                    {
                        "video_num_frames": len(frame_ids),
                        "video_height": int(info["features"][camera]["shape"][0]),
                        "video_width": int(info["features"][camera]["shape"][1]),
                        "text_emb": text_emb,
                        "text": text,
                        "frame_ids": frame_ids,
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "fps": args.fps,
                        "ori_fps": ori_fps,
                    }
                )
                torch.save(latent_dict, output_file)
                print(f"saved {output_file}")


if __name__ == "__main__":
    main()
