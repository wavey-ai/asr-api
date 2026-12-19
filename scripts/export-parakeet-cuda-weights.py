#!/usr/bin/env python3
"""Pack a NeMo Parakeet TDT 0.6B v3 `.nemo` archive into the zero-ONNX
`weights.bin` + `tokens.txt` bundle consumed by `crates/asr-cuda`.

Pre-packs:
  - Exact NeMo Hann window and Slaney 128-mel filterbank in FP32
  - 8x depthwise-striding subsampling convs in FP32 + `out` linear in BF16
  - 24 FastConformer layers with stacked QKV [3072, 1024] BF16 matrices and
    BatchNorm folded into depthwise conv weights/biases
  - 2-layer LSTM decoder with pre-summed ih+hh biases + BF16 joint network
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import struct
import tarfile

import torch


def resolve_nemo_path(args: argparse.Namespace) -> pathlib.Path:
    if args.nemo_path:
        return pathlib.Path(args.nemo_path)
    from huggingface_hub import hf_hub_download

    filename = args.nemo_filename or f"{args.model_name.split('/')[-1]}.nemo"
    downloaded = hf_hub_download(repo_id=args.model_name, filename=filename)
    return pathlib.Path(downloaded)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack Parakeet TDT 0.6B v3 weights for Wavey's native CUDA backend"
    )
    parser.add_argument(
        "--model-name",
        default="nvidia/parakeet-tdt-0.6b-v3",
        help="Hugging Face model repo ID (ignored if --nemo-path is given)",
    )
    parser.add_argument("--nemo-filename", default=None, help="Optional .nemo filename inside repo")
    parser.add_argument("--nemo-path", default=None, help="Path to an existing local .nemo archive")
    parser.add_argument("--output-dir", required=True, help="Output bundle directory")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nemo_path = resolve_nemo_path(args)

    with tarfile.open(nemo_path, "r") as tf:
        names = tf.getnames()
        wname = "./model_weights.ckpt" if "./model_weights.ckpt" in names else "model_weights.ckpt"
        sd = torch.load(io.BytesIO(tf.extractfile(wname).read()), map_location="cpu", weights_only=True)

        vocab_lines: list[str] = []
        for member in tf.getmembers():
            if member.name.endswith("vocab.txt"):
                raw = tf.extractfile(member).read()
                (out_dir / "vocab.txt").write_bytes(raw)
                vocab_lines = [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
                break

    if not vocab_lines:
        raise RuntimeError("vocab.txt not found inside .nemo archive")

    # Write tokens.txt ("<piece> <id>", plus <blk> at index vocab_size)
    with (out_dir / "tokens.txt").open("w", encoding="utf-8") as f:
        for idx, piece in enumerate(vocab_lines):
            f.write(f"{piece} {idx}\n")
        f.write(f"<blk> {len(vocab_lines)}\n")

    tensors: list[dict] = []
    blob = bytearray()

    def add_tensor(name: str, t: torch.Tensor, dtype: str) -> None:
        t = t.detach().cpu().contiguous()
        if dtype == "bf16":
            raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        elif dtype == "f32":
            raw = t.to(torch.float32).numpy().tobytes()
        else:
            raise ValueError(f"unsupported dtype: {dtype}")
        pad = (-len(blob)) % 64
        if pad:
            blob.extend(b"\x00" * pad)
        offset = len(blob)
        blob.extend(raw)
        tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(t.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
        )

    # Stage 0: Mel frontend
    add_tensor("mel.window", sd["preprocessor.featurizer.window"], "f32")
    add_tensor("mel.fb", sd["preprocessor.featurizer.fb"].squeeze(0), "f32")

    # Stage 1: 8x dw_striding subsampling
    for k in [
        "encoder.pre_encode.conv.0.weight",
        "encoder.pre_encode.conv.0.bias",
        "encoder.pre_encode.conv.2.weight",
        "encoder.pre_encode.conv.2.bias",
        "encoder.pre_encode.conv.3.weight",
        "encoder.pre_encode.conv.3.bias",
        "encoder.pre_encode.conv.5.weight",
        "encoder.pre_encode.conv.5.bias",
        "encoder.pre_encode.conv.6.weight",
        "encoder.pre_encode.conv.6.bias",
    ]:
        add_tensor(k.replace("encoder.", ""), sd[k], "f32")
    add_tensor("pre_encode.out.weight", sd["encoder.pre_encode.out.weight"], "bf16")
    add_tensor("pre_encode.out.bias", sd["encoder.pre_encode.out.bias"], "f32")

    # Stage 2: 24 FastConformer layers
    for i in range(24):
        p = f"encoder.layers.{i}"
        lp = f"layers.{i}"

        add_tensor(f"{lp}.norm_ff1.w", sd[f"{p}.norm_feed_forward1.weight"], "f32")
        add_tensor(f"{lp}.norm_ff1.b", sd[f"{p}.norm_feed_forward1.bias"], "f32")
        add_tensor(f"{lp}.ff1.l1", sd[f"{p}.feed_forward1.linear1.weight"], "bf16")
        add_tensor(f"{lp}.ff1.l2", sd[f"{p}.feed_forward1.linear2.weight"], "bf16")

        add_tensor(f"{lp}.norm_att.w", sd[f"{p}.norm_self_att.weight"], "f32")
        add_tensor(f"{lp}.norm_att.b", sd[f"{p}.norm_self_att.bias"], "f32")
        w_qkv = torch.cat(
            [
                sd[f"{p}.self_attn.linear_q.weight"],
                sd[f"{p}.self_attn.linear_k.weight"],
                sd[f"{p}.self_attn.linear_v.weight"],
            ],
            dim=0,
        )
        add_tensor(f"{lp}.att.qkv", w_qkv, "bf16")
        add_tensor(f"{lp}.att.pos", sd[f"{p}.self_attn.linear_pos.weight"], "bf16")
        add_tensor(f"{lp}.att.out", sd[f"{p}.self_attn.linear_out.weight"], "bf16")
        add_tensor(f"{lp}.att.pos_u", sd[f"{p}.self_attn.pos_bias_u"], "f32")
        add_tensor(f"{lp}.att.pos_v", sd[f"{p}.self_attn.pos_bias_v"], "f32")

        add_tensor(f"{lp}.norm_conv.w", sd[f"{p}.norm_conv.weight"], "f32")
        add_tensor(f"{lp}.norm_conv.b", sd[f"{p}.norm_conv.bias"], "f32")
        add_tensor(f"{lp}.conv.pw1", sd[f"{p}.conv.pointwise_conv1.weight"].squeeze(-1), "bf16")
        dw_w = sd[f"{p}.conv.depthwise_conv.weight"].squeeze(1).float()
        bn_w = sd[f"{p}.conv.batch_norm.weight"].float()
        bn_b = sd[f"{p}.conv.batch_norm.bias"].float()
        bn_mean = sd[f"{p}.conv.batch_norm.running_mean"].float()
        bn_var = sd[f"{p}.conv.batch_norm.running_var"].float()
        scale = bn_w / torch.sqrt(bn_var + 1e-5)
        add_tensor(f"{lp}.conv.dw_w", dw_w * scale.unsqueeze(1), "f32")
        add_tensor(f"{lp}.conv.dw_b", bn_b - bn_mean * scale, "f32")
        add_tensor(f"{lp}.conv.pw2", sd[f"{p}.conv.pointwise_conv2.weight"].squeeze(-1), "bf16")

        add_tensor(f"{lp}.norm_ff2.w", sd[f"{p}.norm_feed_forward2.weight"], "f32")
        add_tensor(f"{lp}.norm_ff2.b", sd[f"{p}.norm_feed_forward2.bias"], "f32")
        add_tensor(f"{lp}.ff2.l1", sd[f"{p}.feed_forward2.linear1.weight"], "bf16")
        add_tensor(f"{lp}.ff2.l2", sd[f"{p}.feed_forward2.linear2.weight"], "bf16")

        add_tensor(f"{lp}.norm_out.w", sd[f"{p}.norm_out.weight"], "f32")
        add_tensor(f"{lp}.norm_out.b", sd[f"{p}.norm_out.bias"], "f32")

    # Stage 3 & 4: Decoder + Joint
    add_tensor("dec.embed", sd["decoder.prediction.embed.weight"], "f32")
    for layer in (0, 1):
        add_tensor(f"dec.lstm.w_ih_l{layer}", sd[f"decoder.prediction.dec_rnn.lstm.weight_ih_l{layer}"], "bf16")
        add_tensor(f"dec.lstm.w_hh_l{layer}", sd[f"decoder.prediction.dec_rnn.lstm.weight_hh_l{layer}"], "bf16")
        b_sum = (
            sd[f"decoder.prediction.dec_rnn.lstm.bias_ih_l{layer}"].float()
            + sd[f"decoder.prediction.dec_rnn.lstm.bias_hh_l{layer}"].float()
        )
        add_tensor(f"dec.lstm.b_l{layer}", b_sum, "f32")

    add_tensor("joint.enc.w", sd["joint.enc.weight"], "bf16")
    add_tensor("joint.enc.b", sd["joint.enc.bias"], "f32")
    add_tensor("joint.pred.w", sd["joint.pred.weight"], "bf16")
    add_tensor("joint.pred.b", sd["joint.pred.bias"], "f32")
    add_tensor("joint.net.w", sd["joint.joint_net.2.weight"], "bf16")
    add_tensor("joint.net.b", sd["joint.joint_net.2.bias"], "f32")

    header = json.dumps(
        {
            "version": 1,
            "n_layers": 24,
            "d_model": 1024,
            "n_heads": 8,
            "pred_hidden": 640,
            "joint_hidden": 640,
            "vocab_size": len(vocab_lines),
            "blank_idx": len(vocab_lines),
            "durations": [0, 1, 2, 3, 4],
            "tensors": tensors,
        }
    ).encode("utf-8")
    header_pad = (-(16 + len(header))) % 64

    weights_path = out_dir / "weights.bin"
    with weights_path.open("wb") as f:
        f.write(b"WPKTDT01")
        f.write(struct.pack("<Q", len(header) + header_pad))
        f.write(header)
        f.write(b" " * header_pad)
        f.write(blob)

    print(
        f"Packed {len(tensors)} tensors from {nemo_path.name} -> "
        f"{weights_path} ({weights_path.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
