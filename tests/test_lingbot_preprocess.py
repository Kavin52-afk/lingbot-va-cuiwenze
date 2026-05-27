import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch
import numpy as np


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_preprocess_shell_scripts_wrap_container_entrypoints():
    root = Path(__file__).resolve().parents[1]
    prepare_script = root / "dataset" / "preprocess" / "prepare_data_format.sh"
    extract_script = root / "dataset" / "preprocess" / "extract_wan_latents.sh"

    assert prepare_script.is_file()
    assert extract_script.is_file()

    prepare_text = prepare_script.read_text(encoding="utf-8")
    extract_text = extract_script.read_text(encoding="utf-8")

    assert "singularity exec --nv --no-home" in prepare_text
    assert "python -m dataset.preprocess.data_format" in prepare_text
    assert "srun" in extract_text
    assert "--gres=\"gpu:${GPUS_PER_NODE}\"" in extract_text
    assert "--job-name=\"${JOB_NAME}\"" in extract_text
    assert "singularity exec --nv --no-home" in extract_text
    assert "--ntasks=\"${NTASKS}\"" in extract_text
    assert "--ntasks-per-node=\"${NTASKS_PER_NODE}\"" in extract_text
    assert "Wan2.2_VAE.pth" not in extract_text
    assert "--vae-path" not in extract_text
    assert "--num-shards" in extract_text
    assert "--shard-index" in extract_text
    assert "CUDA_VISIBLE_DEVICES" in extract_text
    assert "LOCAL_RANK" in extract_text
    assert "RUNTIME_DEVICE=\"cuda:0\"" in extract_text
    assert "TEXT_ENCODER_DEVICE" in extract_text
    assert "--vae-frame-chunk-size" not in extract_text
    assert "pip install flash-attn --no-build-isolation" not in extract_text
    assert "python dataset/preprocess/feature_extractor.py" in extract_text
    assert "images.rgb.head images.rgb.hand_left images.rgb.hand_right" in extract_text

    extractor_text = (root / "dataset" / "preprocess" / "feature_extractor.py").read_text(
        encoding="utf-8"
    )
    assert "wan_va.modules.utils" not in extractor_text
    assert "Wan2.2_VAE.pth" not in extractor_text
    assert "--vae-path" not in extractor_text
    assert "--num-shards" in extractor_text
    assert "--shard-index" in extractor_text


def test_training_entrypoint_supports_num_steps_smoke_override():
    root = Path(__file__).resolve().parents[1]
    train_text = (root / "wan_va" / "train.py").read_text(encoding="utf-8")

    assert "--num-steps" in train_text
    assert "config.num_steps = args.num_steps" in train_text


def test_prepare_lingbot_dataset_adds_action_column_and_action_config(tmp_path):
    from dataset.preprocess.data_format import prepare_lingbot_dataset

    root = tmp_path / "demo"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    info = {
        "codebase_version": "v2.1",
        "fps": 30,
        "features": {
            "actions.left_joint.position": {"dtype": "float32", "shape": [6]},
            "actions.left_gripper.position": {"dtype": "float32", "shape": [1]},
            "actions.right_joint.position": {"dtype": "float32", "shape": [6]},
            "actions.right_gripper.position": {"dtype": "float32", "shape": [1]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    _write_jsonl(
        root / "meta" / "episodes.jsonl",
        [{"episode_index": 0, "tasks": ["put dish"], "length": 2}],
    )

    pd.DataFrame(
        {
            "actions.left_joint.position": [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]],
            "actions.left_gripper.position": [0.1, 0.2],
            "actions.right_joint.position": [[7, 8, 9, 10, 11, 12], [12, 11, 10, 9, 8, 7]],
            "actions.right_gripper.position": [0.3, 0.4],
        }
    ).to_parquet(root / "data" / "chunk-000" / "episode_000000.parquet", index=False)

    summary = prepare_lingbot_dataset(root, action_text="Put the dish into the oven.")

    assert summary["episodes_updated"] == 1
    assert summary["parquets_updated"] == 1

    episode = json.loads((root / "meta" / "episodes.jsonl").read_text().splitlines()[0])
    assert episode["action_config"] == [
        {
            "start_frame": 0,
            "end_frame": 2,
            "action_text": "Put the dish into the oven.",
        }
    ]

    table = pq.read_table(root / "data" / "chunk-000" / "episode_000000.parquet")
    assert "action" in table.schema.names
    assert len(table["action"][0].as_py()) == 30
    assert table["action"][0].as_py() == (
        [0.0] * 7
        + [0.0] * 7
        + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0]
        + [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 0.0]
        + [0.1, 0.3]
    )


def test_build_latent_record_matches_lingbot_loader_contract():
    from dataset.preprocess.feature_extractor import build_latent_record

    latent = torch.arange(1 * 48 * 2 * 3 * 4, dtype=torch.float32).reshape(
        1, 48, 2, 3, 4
    )
    text_emb = torch.ones(1, 226, 4096, dtype=torch.float32)

    record = build_latent_record(
        latent=latent,
        text_emb=text_emb,
        text="Put the dish into the oven.",
        frame_ids=[0, 3, 6, 9, 12],
        start_frame=0,
        end_frame=15,
        fps=10,
        ori_fps=30,
        video_height=360,
        video_width=640,
    )

    assert record["latent"].shape == (2 * 3 * 4, 48)
    assert record["latent"].dtype == torch.bfloat16
    assert record["latent_num_frames"] == 2
    assert record["latent_height"] == 3
    assert record["latent_width"] == 4
    assert record["text_emb"].shape == (226, 4096)
    assert record["text_emb"].dtype == torch.bfloat16
    assert record["frame_ids"] == [0, 3, 6, 9, 12]
    assert record["text"] == "Put the dish into the oven."


def test_encode_video_latent_uses_wan_vae_encode_path(monkeypatch):
    import dataset.preprocess.feature_extractor as feature_extractor

    class FakeConfig:
        latents_mean = [0.0]
        latents_std = [1.0]

    class FakePosterior:
        def __init__(self, mean):
            self.mean = mean

        def mode(self):
            return self.mean

    class FakeVAE:
        config = FakeConfig()

        def __init__(self):
            self.calls = []

        def encode(self, video, return_dict=False):
            self.calls.append(("encode", tuple(video.shape), return_dict))
            frames = video.shape[2]
            mu = torch.ones(1, 1, frames, 1, 1, device=video.device, dtype=video.dtype)
            return (FakePosterior(mu),)

        def clear_cache(self):
            self.calls.append(("clear_cache",))

    fake_vae = FakeVAE()
    models = feature_extractor.ExtractorModels(
        model_root=Path("."),
        vae=fake_vae,
        streaming_vae=None,
        tokenizer=None,
        text_encoder=None,
        device=torch.device("cpu"),
        text_encoder_device=torch.device("cpu"),
        dtype=torch.float32,
    )
    frames = np.zeros((5, 4, 4, 3), dtype=np.uint8)

    latent = feature_extractor.encode_video_latent(
        frames,
        models,
        height=4,
        width=4,
        vae_frame_chunk_size=2,
    )

    assert fake_vae.calls == [("encode", (1, 3, 5, 4, 4), False), ("clear_cache",)]
    assert latent.shape == (1, 1, 5, 1, 1)


def test_read_video_frames_falls_back_to_ffmpeg(monkeypatch, tmp_path):
    import dataset.preprocess.feature_extractor as feature_extractor

    expected = np.zeros((2, 4, 5, 3), dtype=np.uint8)

    def fail_backend(*args, **kwargs):
        raise ValueError("backend failed")

    monkeypatch.setattr(feature_extractor, "_read_video_with_decord", fail_backend)
    monkeypatch.setattr(feature_extractor, "_read_video_with_cv2", fail_backend)
    monkeypatch.setattr(
        feature_extractor,
        "_read_video_with_ffmpeg",
        lambda video_path, frame_ids: expected,
    )

    frames = feature_extractor.read_video_frames(tmp_path / "video.mp4", [0, 3])

    assert frames is expected
