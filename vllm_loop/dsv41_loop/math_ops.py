"""Bit-exact PyTorch math and weight loading for DeepSeek-V4.1 stem loop adapters.

Matches `exl3_mlx/loop.py` (`entry_apply`, `loop_cd`, `anchor_only_loop`, `LoopSpec`)
and `tools/loop_export_sushi.py` (`sushi-dsv41-loop-v1` & `exl3-mlx-dsv41-loop-v1`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

ENTRY_EPS: float = 1e-6


def _rms(x: torch.Tensor) -> torch.Tensor:
    """RMS along last dimension in fp32 with epsilon=1e-6."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    delta_rms_match: bool = False,
) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream.

    Args:
        anchor: `[T, hc, D]` (typically bf16)
        s: `[T, hc, D]` (previous pass core output)
        gs, gm: `[hc, D]` fp32
        a: `[2*D, r]` fp32
        b: `[r, D]` fp32
        zero_short_circuit: When True (offline/test only), check `count_nonzero` on
            `gs`/`gm`. Hot runtime callers should check precomputed `ew.is_zero`
            instead to avoid GPU->CPU syncs.
        delta_rms_match: When True, scales `delta` to `anchor` stream RMS and gates by `tanh(gm)`.

    Returns:
        `[T, hc, D]` in `anchor.dtype` (fp32 internally, rounded once).
    """
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
        return anchor

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _rms(ns))
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)
    if delta_rms_match:
        gm_term = torch.tanh(gm) * (delta * (rms_af / _rms(delta)))
    else:
        gm_term = gm * delta
    out = af + torch.tanh(gs) * (s_hat - af) + gm_term
    return out.to(anchor.dtype)


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
) -> torch.Tensor:
    """LoopCD-Hidden (arXiv:2610.02185), exact match to `exl3_mlx.loop.loop_cd`.

    Pushes `final` further from `ref` in fp32 and matches per-(token, stream) RMS
    back to `final`, rounding once to `final.dtype`.
    """
    if omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)
    pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_rms(mf) / _rms(pushed))
    return out.to(final.dtype)


def lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute `(scale * ((x_f32 @ a) @ b)).to(out_dtype)` with fp32 intermediates.

    `a`: `[in_dim, r]` fp32, `b`: `[r, out_dim]` fp32.
    """
    z = torch.matmul(torch.matmul(x.to(torch.float32), a), b)
    return (z * float(scale)).to(out_dtype)


def grouped_wo_a_lora_delta(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Grouped `wo_a` LoRA delta over local attention head groups (fp32 reference).

    Args:
        x_groups: `[T, G_local, group_in]` (bf16 inverse-rotated attention outputs)
        a_groups: `[G_local, group_in, r]` fp32
        b_groups: `[G_local, r, group_out]` fp32
    Returns:
        `[T, G_local, group_out]` in `out_dtype`.
    """
    xf = x_groups.to(torch.float32)
    xt = xf.transpose(0, 1)                 # [G_local, T, group_in]
    mid = torch.bmm(xt, a_groups)           # [G_local, T, r]
    out = torch.bmm(mid, b_groups)          # [G_local, T, group_out]
    return (out.transpose(0, 1) * float(scale)).to(out_dtype)


def lora_addmm(
    base: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b_scaled: torch.Tensor,
) -> torch.Tensor:
    """Fast Tensor-Core `base + (x @ a) @ b_scaled` with pre-folded scale, zero `.clone()`, and zero fp32 casts.

    When `base`, `x`, and `(a, b_scaled)` share `bfloat16` on GPU (the default serving path), executes in just 2
    cuBLASLt BF16 Tensor-Core GEMMs (`mm` + `addmm` with FP32 internal accumulation) instead of 6–13 FP32/cast/copy kernels.
    """
    out_dim = b_scaled.shape[1]
    if base.shape[-1] != out_dim or base.shape[:-1] != x.shape[:-1]:
        raise ValueError(
            f"lora_addmm shape mismatch: base={tuple(base.shape)}, x={tuple(x.shape)}, out_dim={out_dim}"
        )
    if base.numel() == 0 or a.shape[1] == 0:
        return base
    x_in = x if x.dtype == a.dtype else x.to(a.dtype)
    x_2d = x_in.reshape(-1, a.shape[0])
    if not (
        x_2d.is_contiguous()
        or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))
    ):
        x_2d = x_2d.contiguous()
    mid = torch.mm(x_2d, a)
    if base.device.type != "cpu" and base.dtype == a.dtype and base.is_contiguous():
        return torch.addmm(base.view(-1, out_dim), mid, b_scaled).view(base.shape)
    delta = torch.mm(mid, b_scaled).view(base.shape)
    if delta.dtype == base.dtype:
        return base + delta
    return (base.to(torch.float32) + delta.to(torch.float32)).to(base.dtype)


def lora_mm_pair(
    x: torch.Tensor,
    a: torch.Tensor,
    b_scaled: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast Tensor-Core `(x @ a) @ b_scaled` for RowParallel sites requiring TP all-reduce before residual add."""
    if x.numel() == 0:
        return x.new_zeros((*x.shape[:-1], b_scaled.shape[1]), dtype=out_dtype)
    x_in = x if x.dtype == a.dtype else x.to(a.dtype)
    d = torch.mm(torch.mm(x_in.reshape(-1, a.shape[0]), a), b_scaled).view(*x.shape[:-1], b_scaled.shape[1])
    return d if d.dtype == out_dtype else d.to(out_dtype)


def grouped_wo_a_lora_add(
    z: torch.Tensor,
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_scaled_groups: torch.Tensor,
) -> torch.Tensor:
    """Fast Tensor-Core `z + bmm(bmm(x_groups^T, a_groups), b_scaled_groups)^T` with pre-folded scale."""
    if z.numel() == 0:
        return z
    xg = x_groups if x_groups.dtype == a_groups.dtype else x_groups.to(a_groups.dtype)
    mid = torch.bmm(xg.transpose(0, 1), a_groups)
    d = torch.bmm(mid, b_scaled_groups).transpose(0, 1)
    return z + (d if d.dtype == z.dtype else d.to(z.dtype))


def pad_and_slice_column(
    b: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    """Zero-pad `b: [r, out_total]` to `tp_size * partition_size` then slice rank's shard."""
    total_padded = tp_size * partition_size
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds tp_size*partition_size={total_padded}"
        )
    if b.shape[1] < total_padded:
        pad = b.new_zeros((b.shape[0], total_padded - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    start = tp_rank * partition_size
    return b[:, start : start + partition_size].contiguous()


def pad_and_slice_row(
    a: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    """Zero-pad `a: [in_total, r]` to `tp_size * partition_size` then slice rank's shard."""
    total_padded = tp_size * partition_size
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds tp_size*partition_size={total_padded}"
        )
    if a.shape[0] < total_padded:
        pad = a.new_zeros((total_padded - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    start = tp_rank * partition_size
    return a[start : start + partition_size, :].contiguous()


@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        def _mv(t: torch.Tensor) -> torch.Tensor:
            # Copy out of file-backed safetensors mmap into anonymous RAM before H2D
            # (prevents GB10 64K-page unified-memory cudaMemcpyHtoD stall on mmap slices).
            return t.to(dtype=torch.float32).clone().contiguous().to(device=device)

        return WorkspaceEntryWeights(
            gs=_mv(self.gs),
            gm=_mv(self.gm),
            a=_mv(self.a),
            b=_mv(self.b),
            is_zero=self.is_zero,
        )

    def anchor_only(self, *, delta_rms_match: bool = False) -> WorkspaceEntryWeights:
        """Exact match to `exl3_mlx.loop.anchor_only_loop`: zero `gs` and state-reading `a[:D]`
        (and zero `gm` when `delta_rms_match=True` to avoid scale-invariant RMS re-inflation)."""
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        gm_anc = torch.zeros_like(self.gm) if delta_rms_match else self.gm.clone()
        is_zero = True if delta_rms_match else bool(torch.count_nonzero(gm_anc) == 0)
        return WorkspaceEntryWeights(
            gs=gs_zero,
            gm=gm_anc,
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
        )


@dataclass
class LayerLoRA:
    """Per-layer LoRA tensors in trainer layout (`A: [in, r]`, `B: [r, out]`, fp32).

    `wo_a` stores stacked `[n_groups, 4096, r]` and `[n_groups, r, 1024]`.
    """

    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))

    def to(self, device: torch.device) -> LayerLoRA:
        def mv(pair: tuple[torch.Tensor, torch.Tensor] | None):
            if pair is None:
                return None
            return (
                pair[0].to(dtype=torch.float32).clone().contiguous().to(device=device),
                pair[1].to(dtype=torch.float32).clone().contiguous().to(device=device),
            )

        return LayerLoRA(
            wq_a=mv(self.wq_a),
            wq_b=mv(self.wq_b),
            wkv=mv(self.wkv),
            wo_a=mv(self.wo_a),
            wo_b=mv(self.wo_b),
            w1=mv(self.w1),
            w3=mv(self.w3),
            w2=mv(self.w2),
        )


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int  # exclusive
    passes: int    # trained pass count (entries 1..passes-1)
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntryWeights]  # keys: 1 .. passes-1
    core_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    coda_lora: dict[int, LayerLoRA]            # layer_id -> LayerLoRA
    delta_rms_match: bool = False

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        """Clamp `pass_idx >= passes` to `passes - 1` (depth extrapolation)."""
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def zeroed(self) -> LoopAdapterBundle:
        """Return a bitwise-identity zero-gate + zero-LoRA-B copy for verification."""
        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
            )

        return LoopAdapterBundle(
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries=z_entries,
            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
            delta_rms_match=self.delta_rms_match,
        )


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    n_groups: int = 8,
) -> dict[int, LayerLoRA]:
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if ka in tensors and kb in tensors:
                setattr(
                    ll,
                    site,
                    (tensors[ka].to(torch.float32), tensors[kb].to(torch.float32)),
                )
        if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
            a_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"].to(torch.float32)
                for g in range(n_groups)
            ]
            b_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_b"].to(torch.float32)
                for g in range(n_groups)
            ]
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
        out[layer_id] = ll
    return out


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def _extract_layer_lora_from_sushi_adapter(adapter_dir: Path) -> dict[int, LayerLoRA]:
    """Load `stqtrain.export_adapter` safetensors (`blocks.{L}.*`) and strictly validate targets."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_safetensors(str(adapter_dir / "adapter.safetensors"))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", 8))
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        # P0-1 fix: `stqtrain.export_adapter` writes `blocks.{L}.*`!
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {
            k: v for k, v in tensors.items() if any(k.startswith(p) for p in prefix_candidates)
        }
        if not layer_keys:
            raise ValueError(
                f"no LoRA tensors found for layer {layer_id} in {adapter_dir} "
                f"(checked prefixes {prefix_candidates})"
            )

        def find_pair(patterns: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight") or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight") or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                if ka is not None and kb is not None:
                    a, b = layer_keys[ka].to(torch.float32), layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"))
        ll.w3 = find_pair(("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"))
        ll.w2 = find_pair(("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"))

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
                if gp is None:
                    raise ValueError(
                        f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}"
                    )
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        # Strict validation: never silently drop expected targets!
        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
                raise ValueError(
                    f"expected LoRA target {tgt!r} (attr={attr}) missing for layer {layer_id} "
                    f"in {adapter_dir}"
                )
        out[layer_id] = ll
    return out


def load_loop_bundle(path: str | Path, *, zero: bool = False) -> LoopAdapterBundle:
    """Load either a raw trainer checkpoint (`ckpt/step-N` or `.../loop`) or a sushi export dir."""
    p = Path(path)
    if (p / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p / "loop")
    elif (p / "loop.json").is_file():
        bundle = _load_from_sushi_export_dir(p)
    else:
        raise FileNotFoundError(
            f"{p}: expected loop_config.json, loop/loop_config.json, or loop.json"
        )
    return bundle.zeroed() if zero else bundle


def _load_from_trainer_loop_dir(loop_dir: Path) -> LoopAdapterBundle:
    cfg: dict[str, Any] = json.loads((loop_dir / "loop_config.json").read_text())
    spec = cfg["spec"]
    if spec.get("lora_mode") != "stem":
        raise ValueError(f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}")
    tensors = load_safetensors(str(loop_dir / "loop.safetensors"))

    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    passes = int(spec["passes"])
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm = tensors[f"loop.entry.p{q}.gm"].to(torch.float32)
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    hc_mult, hidden_size = entries[1].gs.shape
    entry_rank = int(entries[1].a.shape[1])

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )

    core_lora = _extract_layer_lora_from_loop_tensors(tensors, "core", core_layers)
    coda_lora = _extract_layer_lora_from_loop_tensors(tensors, "coda", coda_layers)

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(hidden_size),
        hc_mult=int(hc_mult),
        entry_rank=entry_rank,
        lora_rank=int(spec["lora_rank"]),
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        delta_rms_match=bool(spec.get("delta_rms_match", False)),
    )


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    et = load_safetensors(str(export_dir / "entry.safetensors"))
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    core_lora = (
        _extract_layer_lora_from_sushi_adapter(export_dir / "core")
        if (export_dir / "core" / "adapter_config.json").is_file()
        else {}
    )
    coda_lora = (
        _extract_layer_lora_from_sushi_adapter(export_dir / "coda")
        if (export_dir / "coda" / "adapter_config.json").is_file()
        else {}
    )

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(meta["hidden"]),
        hc_mult=int(meta["hc_mult"]),
        entry_rank=int(meta["entry_rank"]),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        delta_rms_match=bool(meta.get("delta_rms_match", False)),
    )
