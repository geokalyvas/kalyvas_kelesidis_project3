#!/usr/bin/env python3
import argparse
import os
import sys
import time
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


def configure_torch_threads():
    raw_threads = os.environ.get("TORCH_NUM_THREADS", "4")
    try:
        num_threads = max(1, int(raw_threads))
    except ValueError:
        num_threads = 4
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(min(2, num_threads))
    except RuntimeError:
        pass


configure_torch_threads()


def resolve_device(dev_str: str) -> torch.device:
    if dev_str == "cpu":
        return torch.device("cpu")
    if dev_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Ζητήθηκε --device cuda αλλά δεν υπάρχει διαθέσιμη CUDA.")
        return torch.device("cuda")
    if dev_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Μη έγκυρη συσκευή --device: {dev_str}")


def load_images_tsv(cache_dir: str):
    tsv_path = os.path.join(cache_dir, "images.tsv")
    if not os.path.isfile(tsv_path):
        raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο: {tsv_path}")

    records = []
    id_to_rec = {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 6:
                raise ValueError(f"Μη έγκυρη γραμμή {line_num} στο images.tsv: αναμένονται 6 πεδία.")
            img_id, rel_or_abs_path, w_s, h_s, start_s, m_s = parts
            img_path = rel_or_abs_path if os.path.isabs(rel_or_abs_path) else os.path.join(cache_dir, rel_or_abs_path)
            rec = (img_id, img_path, int(w_s), int(h_s), int(start_s), int(m_s))
            records.append(rec)
            id_to_rec[img_id] = rec
    return records, id_to_rec


class ImageListDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.transform = T.Compose([
            T.Resize((256, 256), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        img_path = self.records[idx][1]
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            return self.transform(im)


def run_dino(args):
    device = resolve_device(args.device)
    records, _ = load_images_tsv(args.cache)
    n_images = len(records)
    if n_images == 0:
        raise RuntimeError("Το images.tsv είναι κενό.")

    t_load0 = time.perf_counter()
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits16")
    model.eval().to(device)
    t_load1 = time.perf_counter()

    dataset = ImageListDataset(records)
    raw_workers = os.environ.get("DINO_WORKERS", "2")
    try:
        num_workers = max(0, min(int(raw_workers), os.cpu_count() or 1))
    except ValueError:
        num_workers = 0

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    with torch.inference_mode():
        dummy = torch.zeros((1, 3, 256, 256), dtype=torch.float32, device=device)
        _ = model(dummy)
        del dummy
        if device.type == "cuda":
            torch.cuda.synchronize()

    embeddings = np.empty((n_images, 384), dtype=np.dtype("<f4"))
    offset = 0

    t_inf0 = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=(device.type == "cuda"))
            feats = model(batch)
            if feats.ndim != 2 or feats.shape[1] != 384:
                raise RuntimeError(f"Απροσδόκητη διάσταση εξόδου DINO: {tuple(feats.shape)}")
            feats = F.normalize(feats.float(), p=2, dim=-1)
            bsz = feats.shape[0]
            embeddings[offset:offset + bsz] = feats.cpu().numpy().astype("<f4", copy=False)
            offset += bsz
            del batch, feats
            if offset % 2000 < bsz or offset == n_images:
                print(f"[DINO] {offset}/{n_images} εικόνες...", file=sys.stderr, flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
    t_inf1 = time.perf_counter()

    t_io0 = time.perf_counter()
    out_path = os.path.join(args.cache, "dino.f32")
    tmp_path = out_path + ".tmp"
    embeddings.tofile(tmp_path)
    os.replace(tmp_path, out_path)
    t_io1 = time.perf_counter()

    print(
        f"[DINO] Done on {device}. Load: {(t_load1 - t_load0):.2f}s | "
        f"Extract: {(t_inf1 - t_inf0):.2f}s | Write: {(t_io1 - t_io0):.2f}s",
        file=sys.stderr,
        flush=True,
    )


def run_lightglue(args):
    from lightglue import LightGlue

    device = resolve_device(args.device)
    _, id_to_rec = load_images_tsv(args.cache)

    local_path = os.path.join(args.cache, "local.f32")
    if not os.path.isfile(local_path):
        raise FileNotFoundError(f"Δεν βρέθηκε το αρχείο: {local_path}")

    file_bytes = os.path.getsize(local_path)
    row_floats = 132
    if file_bytes % (row_floats * 4) != 0:
        raise ValueError("Μη έγκυρο μέγεθος αρχείου local.f32.")
    total_pts = file_bytes // (row_floats * 4)
    local_mmap = np.memmap(local_path, dtype="<f4", mode="r", shape=(total_pts, row_floats)) if total_pts > 0 else None

    try:
        pairs = []
        with open(args.pairs, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 3:
                    raise ValueError(f"Μη έγκυρη γραμμή {line_num} στο pairs.tsv.")
                qid, tid, _ = parts
                if qid not in id_to_rec:
                    raise KeyError(f"Άγνωστο query_id στο pairs.tsv: {qid}")
                if tid not in id_to_rec:
                    raise KeyError(f"Άγνωστο target_id στο pairs.tsv: {tid}")
                pairs.append((qid, tid))

        t_load0 = time.perf_counter()
        matcher = LightGlue(features="sift").eval().to(device)
        t_load1 = time.perf_counter()
        print(
            f"[LightGlue] Model loaded on {device} in {(t_load1 - t_load0):.2f}s "
            f"(filter_threshold={matcher.conf.filter_threshold}, pairs={len(pairs)})",
            file=sys.stderr,
            flush=True,
        )

        with torch.inference_mode():
            dummy_feats = {
                "keypoints": torch.rand((1, 64, 2), dtype=torch.float32, device=device) * 256.0,
                "descriptors": F.normalize(torch.rand((1, 64, 128), dtype=torch.float32, device=device), p=2, dim=-1),
                "scales": torch.ones((1, 64), dtype=torch.float32, device=device),
                "oris": torch.zeros((1, 64), dtype=torch.float32, device=device),
                "image_size": torch.tensor([[256.0, 256.0]], dtype=torch.float32, device=device),
            }
            for _ in range(3):
                _ = matcher({"image0": dummy_feats, "image1": dummy_feats})
            del dummy_feats
            if device.type == "cuda":
                torch.cuda.synchronize()

        def build_tensor_dict(img_id: str):
            _, _, w, h, start, m = id_to_rec[img_id]
            if m == 0:
                return None, 0
            if local_mmap is None or start + m > total_pts:
                raise ValueError(f"Εκτός ορίων local.f32 για την εικόνα {img_id}.")
            arr = np.array(local_mmap[start:start + m], dtype=np.float32, copy=True)
            d = {
                "keypoints": torch.from_numpy(arr[:, 0:2]).unsqueeze(0).to(device, non_blocking=(device.type == "cuda")),
                "scales": torch.from_numpy(arr[:, 2]).unsqueeze(0).to(device, non_blocking=(device.type == "cuda")),
                "oris": torch.from_numpy(arr[:, 3]).unsqueeze(0).to(device, non_blocking=(device.type == "cuda")),
                "descriptors": torch.from_numpy(arr[:, 4:132]).unsqueeze(0).to(device, non_blocking=(device.type == "cuda")),
                "image_size": torch.tensor([[float(w), float(h)]], dtype=torch.float32, device=device),
            }
            del arr
            return d, m

        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_out = args.out + ".tmp"

        cached_qid = None
        cached_qdict = None
        cached_qm = 0

        with torch.inference_mode(), open(tmp_out, "w", encoding="utf-8") as fout:
            for qid, tid in pairs:
                if qid != cached_qid:
                    cached_qdict, cached_qm = build_tensor_dict(qid)
                    cached_qid = qid

                tdict, tm = build_tensor_dict(tid)
                if cached_qm == 0 or tm == 0:
                    fout.write(f"{qid}\t{tid}\t0\t0.000000\n")
                    del tdict
                    continue

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred = matcher({"image0": cached_qdict, "image1": tdict})
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()

                ms = (t1 - t0) * 1000.0
                raw_matches = pred["matches"][0].detach().cpu()
                if raw_matches.numel() == 0:
                    fout.write(f"{qid}\t{tid}\t0\t{ms:.6f}\n")
                else:
                    matches = raw_matches.to(torch.int64).numpy()
                    if matches.ndim != 2 or matches.shape[1] != 2:
                        raise RuntimeError(f"Απροσδόκητο σχήμα matches για {qid} -> {tid}: {matches.shape}")
                    if np.any(matches[:, 0] < 0) or np.any(matches[:, 0] >= cached_qm) or np.any(matches[:, 1] < 0) or np.any(matches[:, 1] >= tm):
                        raise ValueError(f"Δείκτες matches εκτός ορίων για {qid} -> {tid}.")
                    k_cnt = int(matches.shape[0])
                    flat = matches.reshape(-1)
                    idx_str = "\t".join(map(str, flat.tolist()))
                    fout.write(f"{qid}\t{tid}\t{k_cnt}\t{ms:.6f}\t{idx_str}\n")

                del pred, raw_matches, tdict

        os.replace(tmp_out, args.out)
    finally:
        if local_mmap is not None:
            del local_mmap


def main():
    parser = argparse.ArgumentParser(description="DINO v1 and LightGlue backend for Project 3.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    p_dino = subparsers.add_parser("dino")
    p_dino.add_argument("--cache", required=True)
    p_dino.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_dino.add_argument("--batch-size", type=int, default=16)

    p_lg = subparsers.add_parser("lightglue")
    p_lg.add_argument("--cache", required=True)
    p_lg.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_lg.add_argument("--pairs", required=True)
    p_lg.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "dino":
        run_dino(args)
    elif args.cmd == "lightglue":
        run_lightglue(args)


if __name__ == "__main__":
    main()