import argparse
import json
import os
import re
import struct
from collections import OrderedDict

import torch


STATE_DICT_KEYS = ("model", "state_dict", "net", "network")
BN_TAGS = ("running_mean", "running_var", "num_batches_tracked")
DEFAULT_FUSE_PAIRS = (
    ("features.0", "features.1"),
    ("features.4", "features.5"),
)


def sanitize_name(name):
    name = name.replace("module.", "", 1)
    name = re.sub(r"[^0-9A-Za-z_.-]+", "_", name)
    return name.replace(".", "_")


def relative_path(path):
    return os.path.relpath(path, start=os.getcwd())


def load_state_dict(pth_path):
    checkpoint = torch.load(pth_path, map_location="cpu")

    if isinstance(checkpoint, OrderedDict):
        return checkpoint, {"checkpoint_type": "OrderedDict"}

    if isinstance(checkpoint, dict):
        for key in STATE_DICT_KEYS:
            value = checkpoint.get(key)
            if isinstance(value, (dict, OrderedDict)):
                meta = {k: v for k, v in checkpoint.items() if k != key and not isinstance(v, torch.Tensor)}
                meta["state_dict_key"] = key
                return value, meta

        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint, {"checkpoint_type": "plain_state_dict"}

    raise ValueError(
        "Unsupported checkpoint format. Expected a state_dict or a dict containing "
        "one of: model, state_dict, net, network."
    )


def fuse_conv_bn_weight(conv_weight, conv_bias, bn_weight, bn_bias, running_mean, running_var, eps):
    conv_weight = conv_weight.detach().cpu()
    if conv_bias is None:
        conv_bias = torch.zeros(conv_weight.shape[0], dtype=conv_weight.dtype)
    else:
        conv_bias = conv_bias.detach().cpu()

    bn_weight = bn_weight.detach().cpu()
    bn_bias = bn_bias.detach().cpu()
    running_mean = running_mean.detach().cpu()
    running_var = running_var.detach().cpu()

    scale = bn_weight / torch.sqrt(running_var + eps)
    fused_weight = conv_weight * scale.reshape(-1, 1, 1, 1)
    fused_bias = bn_bias + (conv_bias - running_mean) * scale
    return fused_weight.contiguous(), fused_bias.contiguous()


def fuse_batch_norms(state_dict, fuse_pairs, eps):
    fused = OrderedDict()
    skipped = set()
    fused_meta = {}

    for conv_prefix, bn_prefix in fuse_pairs:
        conv_w_name = f"{conv_prefix}.weight"
        conv_b_name = f"{conv_prefix}.bias"
        bn_w_name = f"{bn_prefix}.weight"
        bn_b_name = f"{bn_prefix}.bias"
        bn_mean_name = f"{bn_prefix}.running_mean"
        bn_var_name = f"{bn_prefix}.running_var"
        required = (conv_w_name, bn_w_name, bn_b_name, bn_mean_name, bn_var_name)
        missing = [name for name in required if name not in state_dict]
        if missing:
            raise ValueError(f"Cannot fuse {conv_prefix} + {bn_prefix}; missing tensors: {missing}")

        fused_weight, fused_bias = fuse_conv_bn_weight(
            conv_weight=state_dict[conv_w_name],
            conv_bias=state_dict.get(conv_b_name),
            bn_weight=state_dict[bn_w_name],
            bn_bias=state_dict[bn_b_name],
            running_mean=state_dict[bn_mean_name],
            running_var=state_dict[bn_var_name],
            eps=eps,
        )
        fused[conv_w_name] = fused_weight
        fused[conv_b_name] = fused_bias
        fused_meta[conv_w_name] = {
            "fused_from": [conv_w_name, bn_w_name, bn_b_name, bn_mean_name, bn_var_name],
            "bn_eps": eps,
        }
        fused_meta[conv_b_name] = {
            "fused_from": [conv_w_name, conv_b_name, bn_w_name, bn_b_name, bn_mean_name, bn_var_name],
            "bn_eps": eps,
        }
        skipped.update((conv_w_name, conv_b_name, bn_w_name, bn_b_name, bn_mean_name, bn_var_name))
        skipped.add(f"{bn_prefix}.num_batches_tracked")

    for name, tensor in state_dict.items():
        if name in skipped:
            continue
        fused[name] = tensor

    return fused, fused_meta


def float_to_hex(value, dtype):
    if dtype == "float32":
        return f"{struct.unpack('>I', struct.pack('>f', float(value)))[0]:08x}"
    if dtype == "float16":
        half = torch.tensor(float(value), dtype=torch.float16)
        return f"{half.view(torch.uint16).item():04x}"
    raise ValueError(f"Unsupported float dtype: {dtype}")


def int_to_hex(value, bits, signed):
    ivalue = int(value)
    if signed and ivalue < 0:
        ivalue = (1 << bits) + ivalue
    mask = (1 << bits) - 1
    width = (bits + 3) // 4
    return f"{ivalue & mask:0{width}x}"


def quantize_tensor(tensor, dtype, scale=None, zero_point=0):
    tensor = tensor.detach().cpu().contiguous()

    if dtype in ("float32", "float16"):
        return tensor.reshape(-1), None

    if dtype == "int8":
        qmin, qmax = -128, 127
    elif dtype == "uint8":
        qmin, qmax = 0, 255
    elif dtype == "int16":
        qmin, qmax = -32768, 32767
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    if scale is None:
        max_abs = tensor.abs().max().item() if tensor.numel() else 0.0
        scale = max_abs / max(abs(qmin), abs(qmax)) if max_abs > 0 else 1.0

    q = torch.round(tensor / scale + zero_point).clamp(qmin, qmax).to(torch.int64)
    return q.reshape(-1), {"scale": float(scale), "zero_point": int(zero_point), "qmin": qmin, "qmax": qmax}


def format_values(flat_tensor, dtype, values_per_line):
    lines = []
    current = []

    if dtype == "float32":
        convert = lambda x: float_to_hex(x.item(), "float32")
    elif dtype == "float16":
        convert = lambda x: float_to_hex(x.item(), "float16")
    elif dtype == "int8":
        convert = lambda x: int_to_hex(x.item(), 8, signed=True)
    elif dtype == "uint8":
        convert = lambda x: int_to_hex(x.item(), 8, signed=False)
    elif dtype == "int16":
        convert = lambda x: int_to_hex(x.item(), 16, signed=True)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    for value in flat_tensor:
        current.append(convert(value))
        if len(current) == values_per_line:
            lines.append("".join(current))
            current = []

    if current:
        lines.append("".join(current))

    return lines


def export_state_dict(state_dict, out_dir, dtype, values_per_line, params_only, scale, zero_point, tensor_meta=None):
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    tensor_meta = tensor_meta or {}

    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            continue

        is_buffer = any(tag in name for tag in BN_TAGS)
        if is_buffer and params_only:
            continue

        safe_name = sanitize_name(name)
        out_path = os.path.join(out_dir, f"{safe_name}.memh")
        flat, qmeta = quantize_tensor(tensor, dtype=dtype, scale=scale, zero_point=zero_point)
        lines = format_values(flat, dtype=dtype, values_per_line=values_per_line)

        with open(out_path, "w", encoding="ascii") as f:
            f.write("\n".join(lines))
            f.write("\n")

        item = {
            "name": name,
            "file": os.path.basename(out_path),
            "shape": list(tensor.shape),
            "numel": int(tensor.numel()),
            "source_dtype": str(tensor.dtype),
            "export_dtype": dtype,
            "values_per_line": values_per_line,
            "is_buffer": is_buffer,
        }
        item.update(tensor_meta.get(name, {}))
        if qmeta:
            item.update(qmeta)
        manifest.append(item)
        print(f"exported {name:35s} shape={tuple(tensor.shape)!s:18s} -> {out_path}")

    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Export every tensor in a .pth checkpoint to per-layer .memh files.")
    parser.add_argument("pth", help="input .pth checkpoint path")
    parser.add_argument("--out-dir", default="memh_layers", help="output directory")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "int8", "uint8", "int16"),
        default="float32",
        help=".memh value format. float32 uses IEEE754 hex.",
    )
    parser.add_argument("--values-per-line", type=int, default=1, help="number of scalar values packed per .memh line")
    parser.add_argument("--params-only", action="store_true", help="skip BatchNorm running stats and other buffers")
    parser.add_argument(
        "--fuse-bn",
        action="store_true",
        help="fold known Conv2d + BatchNorm2d pairs into Conv2d weight and bias before export",
    )
    parser.add_argument("--bn-eps", type=float, default=1e-5, help="BatchNorm eps used when --fuse-bn is enabled")
    parser.add_argument("--scale", type=float, default=None, help="fixed quant scale for int formats; default uses per-tensor max abs")
    parser.add_argument("--zero-point", type=int, default=0, help="quant zero point for int formats")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.values_per_line < 1:
        raise ValueError("--values-per-line must be >= 1")

    state_dict, checkpoint_meta = load_state_dict(args.pth)
    tensor_meta = {}
    if args.fuse_bn:
        state_dict, tensor_meta = fuse_batch_norms(state_dict, DEFAULT_FUSE_PAIRS, args.bn_eps)
        checkpoint_meta["batch_norm_fused"] = True
        checkpoint_meta["bn_eps"] = args.bn_eps
        checkpoint_meta["fused_pairs"] = [list(pair) for pair in DEFAULT_FUSE_PAIRS]

    manifest = export_state_dict(
        state_dict=state_dict,
        out_dir=args.out_dir,
        dtype=args.dtype,
        values_per_line=args.values_per_line,
        params_only=args.params_only,
        scale=args.scale,
        zero_point=args.zero_point,
        tensor_meta=tensor_meta,
    )

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_pth": relative_path(args.pth),
                "checkpoint_meta": checkpoint_meta,
                "tensor_count": len(manifest),
                "tensors": manifest,
            },
            f,
            indent=2,
        )
    print(f"\nDone. Exported {len(manifest)} tensors. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

