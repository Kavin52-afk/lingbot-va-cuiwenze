import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = (
    REPO_ROOT / "dataset" / "Put_the_dish_into_the_oven_to_heat_it_up"
)
DEFAULT_MODEL_ROOT = REPO_ROOT / "checkpoints" / "lingbot-va-base"
DEFAULT_WAN_ROOT = REPO_ROOT / "checkpoints" / "Wan-AI"


@dataclass
class ExtractorModels:
    model_root: Path
    vae: object
    streaming_vae: object | None
    tokenizer: object
    text_encoder: object
    device: torch.device
    text_encoder_device: torch.device
    dtype: torch.dtype


def load_vae(vae_path, torch_dtype, torch_device):
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(
        vae_path,
        torch_dtype=torch_dtype,
    )
    return vae.to(torch_device)


def load_text_encoder(text_encoder_path, torch_dtype, torch_device):
    from transformers import UMT5EncoderModel

    text_encoder = UMT5EncoderModel.from_pretrained(
        text_encoder_path,
        torch_dtype=torch_dtype,
    )
    return text_encoder.to(torch_device)


def load_tokenizer(tokenizer_path):
    from transformers import T5TokenizerFast

    return T5TokenizerFast.from_pretrained(tokenizer_path)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def has_diffusers_components(model_root: Path) -> bool:
    return (
        (model_root / "vae" / "config.json").is_file()
        and (model_root / "text_encoder" / "config.json").is_file()
        and (model_root / "tokenizer").is_dir()
    )


def find_diffusers_model_roots(search_root: Path) -> list[Path]:
    if not search_root.exists():
        return []
    roots = []
    for vae_config in search_root.rglob("vae/config.json"):
        root = vae_config.parents[1]
        if has_diffusers_components(root):
            roots.append(root)
    return sorted(set(roots), key=lambda p: (("14B" not in p.name), str(p)))


def resolve_model_root(
    model_root: str | Path | None = None,
    wan_root: str | Path = DEFAULT_WAN_ROOT,
) -> Path:
    candidates = []
    if model_root is not None:
        candidates.append(Path(model_root))
    else:
        candidates.append(DEFAULT_MODEL_ROOT)

    for candidate in candidates:
        if has_diffusers_components(candidate):
            return candidate
        found = find_diffusers_model_roots(candidate)
        if found:
            return found[0]

    found = find_diffusers_model_roots(Path(wan_root))
    if found:
        return found[0]

    checked = ", ".join(str(p) for p in candidates + [Path(wan_root)])
    raise FileNotFoundError(
        "Could not find a diffusers-format Wan/LingBot model root with "
        f"'vae', 'text_encoder', and 'tokenizer' subdirectories. Checked: {checked}. "
        "Use a LingBot-VA model root that contains the paired VAE, text_encoder, "
        "and tokenizer."
    )


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def load_extractor_models(
    model_root: str | Path | None = None,
    wan_root: str | Path = DEFAULT_WAN_ROOT,
    device: str | None = None,
    text_encoder_device: str | None = "cpu",
    dtype: str = "auto",
) -> ExtractorModels:
    model_root = resolve_model_root(model_root, wan_root=wan_root)
    torch_device = torch.device(
        device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    torch_text_device = torch.device(text_encoder_device or str(torch_device))
    torch_dtype = resolve_dtype(dtype, torch_device)

    vae = load_vae(
        model_root / "vae",
        torch_dtype=torch_dtype,
        torch_device=torch_device,
    ).eval()
    text_encoder = load_text_encoder(
        model_root / "text_encoder",
        torch_dtype=torch_dtype,
        torch_device=torch_text_device,
    ).eval()
    tokenizer = load_tokenizer(model_root / "tokenizer")
    return ExtractorModels(
        model_root=model_root,
        vae=vae,
        streaming_vae=None,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        device=torch_device,
        text_encoder_device=torch_text_device,
        dtype=torch_dtype,
    )


def discover_video_keys(info: dict) -> list[str]:
    features = info.get("features", {})
    return [
        key
        for key, value in features.items()
        if isinstance(value, dict) and value.get("dtype") == "video"
    ]


def episode_chunk(episode_index: int, info: dict) -> int:
    return episode_index // int(info.get("chunks_size", 1000))


def format_video_path(dataset_root: Path, info: dict, episode_index: int, video_key: str) -> Path:
    chunk = episode_chunk(episode_index, info)
    template = info.get(
        "video_path",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    return dataset_root / template.format(
        episode_chunk=chunk,
        video_key=video_key,
        episode_index=episode_index,
    )


def format_latent_path(
    dataset_root: Path,
    info: dict,
    episode_index: int,
    video_key: str,
    start_frame: int,
    end_frame: int,
) -> Path:
    chunk = episode_chunk(episode_index, info)
    return (
        dataset_root
        / "latents"
        / f"chunk-{chunk:03d}"
        / video_key
        / f"episode_{episode_index:06d}_{start_frame}_{end_frame}.pth"
    )


def iter_episode_segments(episodes: Iterable[dict]) -> Iterable[dict]:
    for episode in episodes:
        action_config = episode.get("action_config")
        if not action_config:
            raise ValueError(
                "episodes.jsonl is missing action_config. Run "
                "`python -m dataset.preprocess.data_format` first."
            )
        for segment in action_config:
            item = {
                "episode_index": int(episode["episode_index"]),
                "tasks": episode.get("tasks", []),
            }
            item.update(segment)
            yield item


def sample_frame_ids(
    start_frame: int,
    end_frame: int,
    ori_fps: float,
    target_fps: float,
    max_frames: int | None = None,
) -> list[int]:
    if end_frame <= start_frame:
        raise ValueError(f"Invalid frame range: {start_frame}..{end_frame}")
    stride = 1
    if target_fps > 0 and ori_fps > target_fps:
        stride = max(1, round(ori_fps / target_fps))
    frame_ids = list(range(start_frame, end_frame, stride))
    if max_frames is not None:
        frame_ids = frame_ids[:max_frames]
    if not frame_ids:
        frame_ids = [start_frame]
    return frame_ids


def _read_video_with_decord(video_path: Path, frame_ids: list[int]) -> np.ndarray:
    from decord import VideoReader, cpu

    reader = VideoReader(str(video_path), ctx=cpu(0))
    clipped_ids = [idx for idx in frame_ids if idx < len(reader)]
    if not clipped_ids:
        raise ValueError(f"No requested frames exist in {video_path}")
    return reader.get_batch(clipped_ids).asnumpy()


def _read_video_with_cv2(video_path: Path, frame_ids: list[int]) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    frames = []
    requested = set(frame_ids)
    current = 0
    ok = True
    while ok and current <= max(requested):
        ok, frame = cap.read()
        if ok and current in requested:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        current += 1
    cap.release()
    if not frames:
        raise ValueError(f"No requested frames could be decoded from {video_path}")
    return np.stack(frames, axis=0)


def _probe_video_shape_with_cv2(video_path: Path) -> tuple[int, int, int | None]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video metadata: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"Could not probe video dimensions: {video_path}")
    return height, width, frame_count if frame_count > 0 else None


def _ffmpeg_select_expr(frame_ids: list[int]) -> str:
    if not frame_ids:
        raise ValueError("frame_ids cannot be empty")
    if len(frame_ids) == 1:
        return f"eq(n\\,{frame_ids[0]})"

    step = frame_ids[1] - frame_ids[0]
    is_regular = step > 0 and all(
        frame_ids[idx] - frame_ids[idx - 1] == step
        for idx in range(1, len(frame_ids))
    )
    if is_regular:
        start = frame_ids[0]
        end = frame_ids[-1]
        return f"between(n\\,{start}\\,{end})*not(mod(n-{start}\\,{step}))"

    return "+".join(f"eq(n\\,{idx})" for idx in frame_ids)


def _read_video_with_ffmpeg(video_path: Path, frame_ids: list[int]) -> np.ndarray:
    height, width, frame_count = _probe_video_shape_with_cv2(video_path)
    if frame_count is not None:
        frame_ids = [idx for idx in frame_ids if idx < frame_count]
    if not frame_ids:
        raise ValueError(f"No requested frames exist in {video_path}")

    select_expr = _ffmpeg_select_expr(frame_ids)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select={select_expr}",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    result = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise ValueError(
            f"ffmpeg failed to decode {video_path}: "
            f"{result.stderr.decode('utf-8', errors='replace').strip()}"
        )

    frame_size = height * width * 3
    if len(result.stdout) < frame_size:
        raise ValueError(f"ffmpeg decoded no requested frames from {video_path}")
    if len(result.stdout) % frame_size != 0:
        raise ValueError(
            f"ffmpeg returned partial raw frames for {video_path}: "
            f"{len(result.stdout)} bytes is not divisible by {frame_size}"
        )
    frame_count_out = len(result.stdout) // frame_size
    frames = np.frombuffer(result.stdout, dtype=np.uint8)
    return frames.reshape(frame_count_out, height, width, 3).copy()


def read_video_frames(video_path: Path, frame_ids: list[int]) -> np.ndarray:
    errors = []
    for backend_name, reader in (
        ("ffmpeg", _read_video_with_ffmpeg),
        ("decord", _read_video_with_decord),
        ("cv2", _read_video_with_cv2),
    ):
        try:
            return reader(video_path, frame_ids)
        except Exception as exc:
            errors.append(f"{backend_name}: {exc}")
    raise ValueError(
        f"No requested frames could be decoded from {video_path}. "
        f"Backend errors: {' | '.join(errors)}"
    )




def resize_video_frames(frames: np.ndarray, height: int, width: int) -> torch.Tensor:
    video = torch.from_numpy(frames).float().permute(0, 3, 1, 2)
    video = F.interpolate(video, size=(height, width), mode="bilinear", align_corners=False)
    return video.permute(1, 0, 2, 3).unsqueeze(0)


def normalize_wan_latents(vae, mu: torch.Tensor) -> torch.Tensor:
    latents_mean = torch.tensor(
        vae.config.latents_mean,
        device=mu.device,
        dtype=torch.float32,
    ).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(
        vae.config.latents_std,
        device=mu.device,
        dtype=torch.float32,
    ).view(1, -1, 1, 1, 1)
    return ((mu.float() - latents_mean) / latents_std).to(mu.dtype)


def encode_video_latent(
    frames: np.ndarray,
    models: ExtractorModels,
    height: int,
    width: int,
    vae_frame_chunk_size: int | None = 64,
) -> torch.Tensor:
    video = resize_video_frames(frames, height=height, width=width)
    video = video / 255.0 * 2.0 - 1.0
    video = video.to(models.device, dtype=models.dtype)
    with torch.inference_mode():
        posterior = models.vae.encode(video, return_dict=False)[0]
        if hasattr(posterior, "mode"):
            mu = posterior.mode()
        elif hasattr(posterior, "mean"):
            mu = posterior.mean
        else:
            mu, _ = torch.chunk(posterior, 2, dim=1)
        latent = normalize_wan_latents(models.vae, mu).cpu()
    if hasattr(models.vae, "clear_cache"):
        models.vae.clear_cache()
    if models.device.type == "cuda":
        torch.cuda.empty_cache()
    return latent


def _clean_prompt(text: str) -> str:
    try:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean

        return prompt_clean(text)
    except Exception:
        return text.strip()


def encode_text(
    text: str,
    models: ExtractorModels,
    max_sequence_length: int = 226,
) -> torch.Tensor:
    text = _clean_prompt(text)
    text_inputs = models.tokenizer(
        [text],
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(models.text_encoder_device)
    mask = text_inputs.attention_mask.to(models.text_encoder_device)
    with torch.inference_mode():
        prompt_embeds = models.text_encoder(input_ids, mask).last_hidden_state
    return prompt_embeds.to(dtype=models.dtype).cpu()


def build_latent_record(
    latent: torch.Tensor,
    text_emb: torch.Tensor,
    text: str,
    frame_ids: list[int],
    start_frame: int,
    end_frame: int,
    fps: int | float,
    ori_fps: int | float,
    video_height: int,
    video_width: int,
) -> dict:
    if latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError(f"Expected latent shape [1, C, F, H, W], got {tuple(latent.shape)}")
    _, channels, num_frames, latent_height, latent_width = latent.shape
    flat_latent = latent[0].permute(1, 2, 3, 0).reshape(-1, channels).contiguous()
    if text_emb.ndim == 3:
        text_emb = text_emb[0]
    return {
        "latent": flat_latent.to(torch.bfloat16).cpu(),
        "latent_num_frames": int(num_frames),
        "latent_height": int(latent_height),
        "latent_width": int(latent_width),
        "video_num_frames": int(len(frame_ids)),
        "video_height": int(video_height),
        "video_width": int(video_width),
        "text_emb": text_emb.to(torch.bfloat16).cpu(),
        "text": text,
        "frame_ids": [int(idx) for idx in frame_ids],
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "fps": int(fps),
        "ori_fps": int(ori_fps),
    }


def save_empty_embedding(dataset_root: Path, models: ExtractorModels) -> Path:
    empty_path = dataset_root / "empty_emb.pt"
    if not empty_path.exists():
        torch.save(encode_text("", models)[0].to(torch.bfloat16), empty_path)
    return empty_path


def extract_dataset_latents(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    model_root: str | Path | None = DEFAULT_MODEL_ROOT,
    wan_root: str | Path = DEFAULT_WAN_ROOT,
    video_keys: list[str] | None = None,
    target_fps: int = 10,
    height: int = 256,
    width: int = 256,
    device: str | None = None,
    text_encoder_device: str | None = "cpu",
    dtype: str = "auto",
    vae_frame_chunk_size: int | None = 64,
    overwrite: bool = False,
    max_frames: int | None = None,
    limit_segments: int | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
) -> dict:
    from tqdm import tqdm

    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(
            f"shard_index must be in [0, {num_shards}), got {shard_index}"
        )

    dataset_root = Path(dataset_root)
    info = read_json(dataset_root / "meta" / "info.json")
    episodes = read_jsonl(dataset_root / "meta" / "episodes.jsonl")
    video_keys = video_keys or discover_video_keys(info)
    if not video_keys:
        raise ValueError("No video keys found. Pass --video-keys explicitly.")

    models = load_extractor_models(
        model_root=model_root,
        wan_root=wan_root,
        device=device,
        text_encoder_device=text_encoder_device,
        dtype=dtype,
    )
    save_empty_embedding(dataset_root, models)

    written = 0
    skipped = 0
    segments = list(iter_episode_segments(episodes))
    if limit_segments is not None:
        segments = segments[:limit_segments]
    total_segments = len(segments)
    if num_shards > 1:
        segments = [
            segment
            for idx, segment in enumerate(segments)
            if idx % num_shards == shard_index
        ]

    desc = (
        f"extract latents shard {shard_index}/{num_shards}"
        if num_shards > 1
        else "extract latents"
    )
    for segment in tqdm(segments, desc=desc):
        episode_index = int(segment["episode_index"])
        start_frame = int(segment["start_frame"])
        end_frame = int(segment["end_frame"])
        text = str(segment.get("action_text") or (segment.get("tasks") or [""])[0])
        text_emb = encode_text(text, models)

        for video_key in video_keys:
            out_path = format_latent_path(
                dataset_root,
                info,
                episode_index,
                video_key,
                start_frame,
                end_frame,
            )
            if out_path.exists() and not overwrite:
                skipped += 1
                continue

            video_path = format_video_path(dataset_root, info, episode_index, video_key)
            if not video_path.exists():
                raise FileNotFoundError(f"Missing video: {video_path}")

            feature_info = info["features"].get(video_key, {}).get("info", {})
            ori_fps = float(feature_info.get("video.fps", info.get("fps", target_fps)))
            frame_ids = sample_frame_ids(
                start_frame=start_frame,
                end_frame=end_frame,
                ori_fps=ori_fps,
                target_fps=target_fps,
                max_frames=max_frames,
            )
            frames = read_video_frames(video_path, frame_ids)
            latent = encode_video_latent(
                frames,
                models,
                height=height,
                width=width,
                vae_frame_chunk_size=vae_frame_chunk_size,
            )
            record = build_latent_record(
                latent=latent,
                text_emb=text_emb,
                text=text,
                frame_ids=frame_ids[: frames.shape[0]],
                start_frame=start_frame,
                end_frame=end_frame,
                fps=target_fps,
                ori_fps=ori_fps,
                video_height=frames.shape[1],
                video_width=frames.shape[2],
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(record, out_path)
            written += 1

    return {
        "dataset_root": str(dataset_root),
        "model_root": str(models.model_root),
        "video_keys": video_keys,
        "num_shards": int(num_shards),
        "shard_index": int(shard_index),
        "total_segments": int(total_segments),
        "segments": len(segments),
        "latents_written": written,
        "latents_skipped": skipped,
        "empty_emb_path": str(dataset_root / "empty_emb.pt"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Wan VAE latents for LingBot-VA post-training."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--wan-root", type=Path, default=DEFAULT_WAN_ROOT)
    parser.add_argument(
        "--video-keys",
        nargs="*",
        default=None,
        help="LeRobot video keys. Defaults to all video features in meta/info.json.",
    )
    parser.add_argument("--target-fps", type=int, default=10)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--text-encoder-device",
        default="cpu",
        help="Device for the UMT5 text encoder. Defaults to CPU to save GPU memory.",
    )
    parser.add_argument("--dtype", default="auto")
    parser.add_argument(
        "--vae-frame-chunk-size",
        type=int,
        default=64,
        help=(
            "Deprecated compatibility option. Wan VAE encode uses its "
            "internal temporal chunking schedule."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--limit-segments", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = extract_dataset_latents(
        dataset_root=args.dataset_root,
        model_root=args.model_root,
        wan_root=args.wan_root,
        video_keys=args.video_keys,
        target_fps=args.target_fps,
        height=args.height,
        width=args.width,
        device=args.device,
        text_encoder_device=args.text_encoder_device,
        dtype=args.dtype,
        vae_frame_chunk_size=args.vae_frame_chunk_size,
        overwrite=args.overwrite,
        max_frames=args.max_frames,
        limit_segments=args.limit_segments,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
