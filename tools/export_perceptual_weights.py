#!/usr/bin/env python3
# Copyright (c) 2026 Geosun. All rights reserved.
"""One-time offline developer tool to freeze VGG-16 + LPIPS + DISTS weights
into GeosunSplat's pure-CUDA binary format (GSPRCP01 v1) and emit deterministic
golden reference scores for CTest parity verification.

Not invoked during CMake build, CTest, or GeosunSplat runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import pathlib
import struct
import sys

import numpy as np
import torch
import torchvision.models as tv_models


MAGIC = b"GSPRCP01"
VERSION = 1
VGG16_CONV_INDICES = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]
VGG16_STAGE_CHANNELS = [64, 128, 256, 512, 512]


def make_synthetic_pair(width: int, height: int, variant: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic [3, H, W] float32 sRGB pairs in [0, 1], bit-reproducible in C++."""
    y = np.arange(height, dtype=np.float32)[:, None]
    x = np.arange(width, dtype=np.float32)[None, :]
    u = x / max(float(width - 1), 1.0)
    v = y / max(float(height - 1), 1.0)

    if variant == 0:
        r = 0.5 + 0.35 * np.sin(6.2831853 * (1.5 * u + 0.5 * v)) + 0.15 * u
        g = 0.5 + 0.35 * np.cos(6.2831853 * (0.75 * u - 1.25 * v))
        b = 0.2 + 0.6 * v + 0.15 * np.sin(12.5663706 * u * v)
        box = ((x >= width // 4) & (x < width // 2) & (y >= height // 4) & (y < height // 2))
        r = np.where(box, 0.85, r)
        g = np.where(box, 0.25, g)
        b = np.where(box, 0.15, b)
        ref = np.clip(np.stack([r, g, b], axis=0), 0.0, 1.0).astype(np.float32)

        # Degraded: 1px shift + slight tint + deterministic high-freq noise
        deg = np.roll(ref, shift=1, axis=2)
        deg[:, :, 0] = ref[:, :, 0]
        noise = 0.06 * np.sin(0.9 * x + 1.3 * y) * np.cos(0.7 * x - 1.1 * y)
        deg[0] = np.clip(deg[0] * 0.95 + 0.03 + noise, 0.0, 1.0)
        deg[1] = np.clip(deg[1] * 1.02 - 0.01 - 0.5 * noise, 0.0, 1.0)
        deg[2] = np.clip(deg[2] + 0.02 + 0.8 * noise, 0.0, 1.0)
        return ref, deg.astype(np.float32)

    if variant == 1:
        chk = (((x.astype(np.int32) // 8) + (y.astype(np.int32) // 8)) & 1).astype(np.float32)
        stripe = 0.5 + 0.5 * np.sin(0.35 * (x + 2.0 * y))
        r = 0.15 + 0.70 * chk
        g = 0.20 + 0.60 * stripe
        b = 0.10 + 0.80 * (0.5 * u + 0.5 * (1.0 - v))
        ref = np.clip(np.stack([r, g, b], axis=0), 0.0, 1.0).astype(np.float32)

        # 3x3 box blur (clamp-to-edge) + subtle contrast reduction
        padded = np.pad(ref, ((0, 0), (1, 1), (1, 1)), mode="edge")
        deg = np.zeros_like(ref)
        for dy in range(3):
            for dx in range(3):
                deg += padded[:, dy : dy + height, dx : dx + width]
        deg = deg / 9.0
        deg = np.clip(0.5 + 0.90 * (deg - 0.5), 0.0, 1.0).astype(np.float32)
        return ref, deg

    # variant == 2: odd prime dimensions (131x97)
    cx = u - 0.5
    cy = v - 0.5
    rad = np.sqrt(cx * cx + cy * cy)
    rings = 0.5 + 0.5 * np.cos(25.1327412 * rad)
    r = 0.25 + 0.65 * rings * (1.0 - 0.4 * u)
    g = 0.15 + 0.70 * (0.5 + 0.5 * np.sin(18.8495559 * u)) * (0.4 + 0.6 * v)
    b = 0.80 - 0.60 * rad
    ref = np.clip(np.stack([r, g, b], axis=0), 0.0, 1.0).astype(np.float32)

    padded = np.pad(ref, ((0, 0), (1, 1), (1, 1)), mode="edge")
    blur = np.zeros_like(ref)
    for dy in range(3):
        for dx in range(3):
            blur += padded[:, dy : dy + height, dx : dx + width]
    blur /= 9.0
    pert = 0.05 * np.sin(0.5 * x * 1.1 + 0.8 * y)
    deg = np.clip(0.65 * blur + 0.35 * ref + pert[None, :, :], 0.0, 1.0).astype(np.float32)
    return ref, deg


def export_weights(out_path: pathlib.Path) -> tuple[int, dict[str, object]]:
    import DISTS_pytorch
    import lpips
    from DISTS_pytorch import DISTS

    vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features.eval()
    lpips_model = lpips.LPIPS(net="vgg", verbose=False).eval()
    dists_model = DISTS(load_weights=False).eval()
    dists_w_path = pathlib.Path(DISTS_pytorch.__file__).resolve().parent / "weights.pt"
    if not dists_w_path.is_file():
        dists_w_path = pathlib.Path(sys.prefix) / "weights.pt"
    dists_w = torch.load(dists_w_path, map_location="cpu", weights_only=False)
    dists_model.alpha.data = dists_w["alpha"]
    dists_model.beta.data = dists_w["beta"]

    # Check exact numerical equivalence between LPIPS ScalingLayer and ImageNet mean/std
    lpips_shift = lpips_model.scaling_layer.shift.detach().cpu().numpy().reshape(3).astype(np.float32)
    lpips_scale = lpips_model.scaling_layer.scale.detach().cpu().numpy().reshape(3).astype(np.float32)
    lpips_mean = (1.0 + lpips_shift) * 0.5
    lpips_std = lpips_scale * 0.5

    dists_mean = dists_model.mean.detach().cpu().numpy().reshape(3).astype(np.float32)
    dists_std = dists_model.std.detach().cpu().numpy().reshape(3).astype(np.float32)

    norm_diff = float(max(np.max(np.abs(lpips_mean - dists_mean)), np.max(np.abs(lpips_std - dists_std))))
    share_stage1 = norm_diff < 1e-5
    flags = 1 if share_stage1 else 0
    print(f"[INFO] LPIPS vs DISTS norm max diff = {norm_diff:.3e} -> share_stage1={share_stage1} (flags={flags})")

    # Verify VGG16 conv weights inside lpips and dists match torchvision VGG16
    for i, idx in enumerate(VGG16_CONV_INDICES):
        w_tv = vgg[idx].weight.detach().cpu()
        # Locate corresponding layer in lpips_model.net
        if idx <= 3:
            w_lp = lpips_model.net.slice1[idx].weight.detach().cpu()
        elif idx <= 8:
            w_lp = lpips_model.net.slice2[idx - 4].weight.detach().cpu()
        elif idx <= 15:
            w_lp = lpips_model.net.slice3[idx - 9].weight.detach().cpu()
        elif idx <= 22:
            w_lp = lpips_model.net.slice4[idx - 16].weight.detach().cpu()
        else:
            w_lp = lpips_model.net.slice5[idx - 23].weight.detach().cpu()
        max_w_diff = float((w_tv - w_lp).abs().max().item())
        if max_w_diff > 1e-6:
            raise RuntimeError(f"VGG layer {i} (idx {idx}) weight mismatch vs LPIPS: {max_w_diff}")

    # Assemble payload
    chunks: list[bytes] = []
    total_conv_params = 0
    for layer_idx, vgg_idx in enumerate(VGG16_CONV_INDICES):
        conv = vgg[vgg_idx]
        w = conv.weight.detach().cpu().numpy().astype(np.float32)  # [Cout, Cin, 3, 3]
        b = conv.bias.detach().cpu().numpy().astype(np.float32)    # [Cout]
        cout, cin, kh, kw = w.shape
        assert kh == 3 and kw == 3
        total_conv_params += w.size

        if layer_idx == 0:
            # Direct Cin=3 kernel: [Cout, KH, KW, Cin]
            w_packed = np.ascontiguousarray(np.transpose(w, (0, 2, 3, 1)).astype(np.float16))
        else:
            # WMMA NHWC implicit-GEMM kernel: [KH, KW, Cin, Cout] == [9*Cin, Cout] row-major
            w_packed = np.ascontiguousarray(np.transpose(w, (2, 3, 1, 0)).astype(np.float16))
        chunks.append(w_packed.tobytes())
        chunks.append(np.ascontiguousarray(b).tobytes())

    # LPIPS linear heads: 64 + 128 + 256 + 512 + 512 = 1472
    lpips_lins = []
    for k, expected_c in enumerate(VGG16_STAGE_CHANNELS):
        lin = getattr(lpips_model, f"lin{k}").model[1].weight.detach().cpu().numpy().reshape(-1).astype(np.float32)
        assert lin.size == expected_c, f"lin{k} size {lin.size} != {expected_c}"
        lpips_lins.append(lin)
    lpips_lin_all = np.ascontiguousarray(np.concatenate(lpips_lins, axis=0).astype(np.float32))
    assert lpips_lin_all.size == 1472

    chunks.append(np.ascontiguousarray(lpips_mean, dtype=np.float32).tobytes())
    chunks.append(np.ascontiguousarray(lpips_std, dtype=np.float32).tobytes())
    chunks.append(lpips_lin_all.tobytes())

    # DISTS weights: alpha [1, 1475, 1, 1], beta [1, 1475, 1, 1], normalized by sum(alpha + beta)
    alpha_raw = dists_model.alpha.detach().cpu().numpy().reshape(-1).astype(np.float64)
    beta_raw = dists_model.beta.detach().cpu().numpy().reshape(-1).astype(np.float64)
    assert alpha_raw.size == 1475 and beta_raw.size == 1475
    w_sum = float(alpha_raw.sum() + beta_raw.sum())
    dists_alpha = np.ascontiguousarray((alpha_raw / w_sum).astype(np.float32))
    dists_beta = np.ascontiguousarray((beta_raw / w_sum).astype(np.float32))

    chunks.append(np.ascontiguousarray(dists_mean, dtype=np.float32).tobytes())
    chunks.append(np.ascontiguousarray(dists_std, dtype=np.float32).tobytes())
    chunks.append(dists_alpha.tobytes())
    chunks.append(dists_beta.tobytes())

    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).digest()
    header = struct.pack("<8sIIQ32s8s", MAGIC, VERSION, flags, len(payload), digest, b"\x00" * 8)
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")
    tmp_path.write_bytes(header + payload)
    tmp_path.replace(out_path)

    print(f"[OK] Wrote {out_path} ({len(header) + len(payload):,} bytes, conv_params={total_conv_params:,})")
    print(f"[OK] Payload SHA-256: {digest.hex()}")

    return flags, {"lpips_model": lpips_model, "dists_model": dists_model}


def compute_golden_references(models: dict[str, object]) -> None:
    import flip_evaluator as flip_eval

    lpips_model = models["lpips_model"]
    dists_model = models["dists_model"]

    configs = [
        ("Pair0_128x128", 128, 128, 0),
        ("Pair1_192x128", 192, 128, 1),
        ("Pair2_131x97", 131, 97, 2),
    ]

    print("\n=== GOLDEN REFERENCE VALUES (copy into tests/test_train.cpp) ===")
    for name, w, h, variant in configs:
        ref, deg = make_synthetic_pair(w, h, variant)

        # Official NVlabs LDR-FLIP: expects HxWx3 float32 sRGB in [0, 1]
        ref_hwc = np.ascontiguousarray(np.transpose(ref, (1, 2, 0)), dtype=np.float32)
        deg_hwc = np.ascontiguousarray(np.transpose(deg, (1, 2, 0)), dtype=np.float32)
        flip_map, flip_mean, _ = flip_eval.evaluate(
            ref_hwc,
            deg_hwc,
            "LDR",
            inputsRGB=True,
            applyMagma=False,
            computeMeanError=True,
            parameters={"ppd": 67.0179},
        )
        flip_p95 = float(np.quantile(flip_map.reshape(-1), 0.95))

        with torch.no_grad():
            t_ref = torch.from_numpy(ref[None, ...])
            t_deg = torch.from_numpy(deg[None, ...])
            lpips_val = float(lpips_model(t_deg * 2.0 - 1.0, t_ref * 2.0 - 1.0).item())
            dists_val = float(dists_model(t_ref, t_deg).item())

        print(
            f"// {name} ({w}x{h}, variant={variant}): "
            f"flip_mean={flip_mean:.6f}f, flip_p95={flip_p95:.6f}f, "
            f"lpips={lpips_val:.6f}f, dists={dists_val:.6f}f"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export GeosunSplat perceptual evaluation weights.")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "resources" / "weights" / "perceptual_vgg16_fp16.bin",
        help="Output .bin path",
    )
    parser.add_argument("--skip-golden", action="store_true", help="Skip computing golden test values")
    args = parser.parse_args()

    _, models = export_weights(args.out)
    if not args.skip_golden:
        compute_golden_references(models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
