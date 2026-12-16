import json
from pathlib import Path
import numpy as np
import soundfile as sf
import pyroomacoustics as pra

BASE_DIR = Path(__file__).resolve().parent
LIBRI_DIR = BASE_DIR / "data" / "raw" / "LibriSpeech"
META_DIR = BASE_DIR / "data" / "full_meta"
RIR_ROOT = BASE_DIR / "data" / "full_rirs"

SR = 16000
MIN_SEC = 4.0
MAX_RIR_LEN = int(0.5 * SR)  # 0.5 秒 = 8000 点
ROOM_COUNTS = {"train": 400, "val": 50, "test": 50}


def collect_by_speaker(split_dir: Path):
    """按说话人 ID 收集长度 >= 4 秒的 16 kHz 语音文件路径。"""
    spk_map = {}
    for f in sorted(split_dir.rglob("*.flac")):
        info = sf.info(str(f))
        if info.samplerate != SR or info.frames < int(MIN_SEC * SR):
            continue
        spk_id = f.parts[-3]
        spk_map.setdefault(spk_id, []).append(str(f.relative_to(BASE_DIR)))
    return spk_map


def build_speech_splits():
    dev_dir = LIBRI_DIR / "dev-clean"
    test_dir = LIBRI_DIR / "test-clean"
    assert dev_dir.exists(), f"未找到 {dev_dir}，请先确认 dev-clean.tar.gz 已解压！"

    rng = np.random.default_rng(42)
    dev_spks = collect_by_speaker(dev_dir)
    dev_ids = sorted(dev_spks.keys())
    rng.shuffle(dev_ids)

    if test_dir.exists():
        test_spks = collect_by_speaker(test_dir)
        test_ids = sorted(test_spks.keys())
        n_tr = int(len(dev_ids) * 0.8)  # 32 训练 / 8 验证
        train_ids = dev_ids[:n_tr]
        val_ids = dev_ids[n_tr:]
        splits = {
            "train": [p for sid in train_ids for p in dev_spks[sid]],
            "val": [p for sid in val_ids for p in dev_spks[sid]],
            "test": [p for sid in test_ids for p in test_spks[sid]],
        }
        spk_summary = {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)}
        mode = "dev-clean (train/val) + test-clean (test)"
    else:
        n_tr = int(len(dev_ids) * 0.70)  # 28 训练 / 6 验证 / 6 测试
        n_va = int(len(dev_ids) * 0.15)
        train_ids = dev_ids[:n_tr]
        val_ids = dev_ids[n_tr : n_tr + n_va]
        test_ids = dev_ids[n_tr + n_va :]
        splits = {
            "train": [p for sid in train_ids for p in dev_spks[sid]],
            "val": [p for sid in val_ids for p in dev_spks[sid]],
            "test": [p for sid in test_ids for p in dev_spks[sid]],
        }
        spk_summary = {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)}
        mode = "dev-clean only (speaker-disjoint 70/15/15)"

    META_DIR.mkdir(parents=True, exist_ok=True)
    out_json = META_DIR / "speech_splits.json"
    with open(str(out_json), "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "speakers": spk_summary, "files": splits}, f, indent=2)

    print(f"[语音切分完成] 模式: {mode}")
    for k in ("train", "val", "test"):
        print(f"  {k:5s}: {spk_summary[k]:2d} 位说话人, {len(splits[k]):4d} 条 >=4s 语音")
    return out_json


def generate_rooms_for_split(split_name: str, num_rooms: int, seed: int):
    out_dir = RIR_ROOT / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    meta = []
    count = 0
    while count < num_rooms:
        room_dim = [
            float(rng.uniform(4.0, 8.0)),
            float(rng.uniform(3.5, 6.5)),
            float(rng.uniform(2.6, 3.6)),
        ]
        # 混响时间 RT60 范围 0.15~0.55 秒（落在论文 [0, 0.6] 秒区间内）
        rt60 = float(rng.uniform(0.15, 0.55))

        try:
            e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
        except ValueError:
            continue

        mic_pos = np.array([
            rng.uniform(0.8, room_dim[0] - 0.8),
            rng.uniform(0.8, room_dim[1] - 0.8),
            rng.uniform(0.85, 1.35),
        ])

        # 近端说话人距离麦克风 0.3~0.8 m
        angle = rng.uniform(0, 2 * np.pi)
        talker_dist = rng.uniform(0.3, 0.8)
        talker_pos = np.array([
            mic_pos[0] + talker_dist * np.cos(angle),
            mic_pos[1] + talker_dist * np.sin(angle),
            rng.uniform(1.1, 1.5),
        ])
        if not (0.3 < talker_pos[0] < room_dim[0] - 0.3 and 0.3 < talker_pos[1] < room_dim[1] - 0.3):
            continue

        # 另一台设备的扬声器距离麦克风 0.5~2.8 m
        spk_pos = np.array([
            rng.uniform(0.5, room_dim[0] - 0.5),
            rng.uniform(0.5, room_dim[1] - 0.5),
            rng.uniform(0.8, 1.4),
        ])
        spk_dist = float(np.linalg.norm(spk_pos - mic_pos))
        if not (0.5 <= spk_dist <= 2.8):
            continue

        room = pra.ShoeBox(
            room_dim,
            fs=SR,
            materials=pra.Material(e_absorption),
            max_order=min(int(max_order), 15),
        )
        room.add_source(talker_pos.tolist())
        room.add_source(spk_pos.tolist())
        room.add_microphone(mic_pos.tolist())
        room.compute_rir()

        h_near = room.rir[0][0][:MAX_RIR_LEN].astype(np.float32)
        h_fb = room.rir[0][1][:MAX_RIR_LEN].astype(np.float32)

        fname = f"room_{count:03d}.npz"
        np.savez(str(out_dir / fname), h_near=h_near, h_fb=h_fb)
        meta.append({
            "file": fname,
            "room_dim": [round(x, 2) for x in room_dim],
            "rt60": round(rt60, 3),
            "talker_mic_dist": round(float(np.linalg.norm(talker_pos - mic_pos)), 2),
            "spk_mic_dist": round(spk_dist, 2),
        })
        count += 1
        if count % 100 == 0 or count == num_rooms:
            print(f"  [{split_name}] 已生成 {count}/{num_rooms} 个房间")

    with open(str(out_dir / "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    build_speech_splits()
    print("\n开始生成 500 个虚拟会议室 RIR（约 30~60 秒）...")
    generate_rooms_for_split("train", ROOM_COUNTS["train"], seed=101)
    generate_rooms_for_split("val", ROOM_COUNTS["val"], seed=202)
    generate_rooms_for_split("test", ROOM_COUNTS["test"], seed=303)
    print("\n全部正式数据准备完成！")