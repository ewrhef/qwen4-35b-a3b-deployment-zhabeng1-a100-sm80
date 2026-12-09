"""LoopUS recurrent depth (K passes) for SGLang 1.0.0 Qwen4-Exp -- **virtual layers**.

WHY THIS FILE EXISTS (v3): v2 kept the physical 40-layer stack and re-ran L12..L27 K
times.  That reuses ONE RadixAttention KV slot and ONE GatedDeltaNet state slot per core
layer for every loop pass, so pass p reads the K/V written by pass p' -- and a
"same prompt twice greedy" test cannot see it (deterministic corruption is still
deterministic).  The authoritative runtime (`yhfgyyf/looped-Qwen3.8-Qwen4`) instead
EXPANDS the core layers into K weight-sharing *virtual* layers so every pass owns its own
KV cache row and its own recurrent state:

    qwen3_5_loopus.py:159   virt_idx = loop_start + p * core_len + off
    qwen3_5_loopus.py:56    map_physical_name_to_virtual_names()  (physical name -> K names)
    qwen3_5_loopus.patch:77 forward is a plain sequential walk over the expanded stack,
                            gates injected only at pass boundaries.

So a Qwen4 stack becomes 12 prefix + 3x16 core + 12 coda = 72 virtual layers
(full attention every 4th layer -> 18 QSA layers, 54 GDN layers).

WHAT SGLANG 1.0.0 NEEDS TO AGREE WITH THAT (verified in the 1.0.0 sources, not assumed):

  * `model_config.num_hidden_layers` drives `ModelLayerInfo.end_layer` and therefore the
    `start_layer <= i < end_layer` filter that trims `full_attention_layer_ids`
    (`kv_cache_configurator.py:2797`).  => the on-disk config MUST declare 72 layers and
    72 `layer_types`; otherwise only the first 10 attention ids survive.
  * `Qwen3NextConfig.full_attention_layer_ids` / `linear_layer_ids` are PROPERTIES over
    `layers_block_type` (computed from `layer_types`), so the same config yields 18 KV
    layers and 54 mamba layers for free.
  * the KV pool indexes layers through `full_attention_layer_id_mapping`, so virtual
    (non-contiguous) ids 3,7,11,...,71 are supported.
  * but `make_layers(config.num_hidden_layers, ...)` would BUILD 72 real modules = 3x the
    core weights.  => we build with a temporarily-shrunk config view (40) and then
    replace `self.layers` with 12 prefix + 3x16 shared-weight core clones + 12 coda
    clones (params/buffers are shared by object identity, only the shells are new).

Weight loading: the coda modules now live at virtual ids 60..71, so a physical
`model.layers.28.*` tensor must be loaded as `model.layers.60.*`; prefix and core names
are unchanged (the p=0 modules keep their physical ids and share their tensors with the
p>0 clones, so a single load reaches all passes).

Env:
  SGLANG_QWEN4_LOOPUS_CKPT   adapter .pt (enables everything)
  SGLANG_QWEN4_LOOP_K        passes, default 3, clamped to adapter max_loops
  SGLANG_QWEN4_LOOPUS_MERGE  "0" -> skip the weight merge (dry inspect only)
  SGLANG_QWEN4_LOOPUS_DEBUG  "1" -> log the h0/h_prev shapes of the first forward
"""
import collections
import copy
import logging
import os
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_MARK = "_qwen4_loopus_port"
_LAYER_RE = re.compile(r"(^|\.)layers\.(\d+)\.")


def ckpt_path() -> Optional[str]:
    p = os.environ.get("SGLANG_QWEN4_LOOPUS_CKPT", "").strip()
    return p or None


def loop_k() -> int:
    try:
        return max(1, int(os.environ.get("SGLANG_QWEN4_LOOP_K", "3")))
    except ValueError:
        return 3


class _GroupedRMSNorm(nn.Module):
    def __init__(self, dim: int, group_size: int = 2048, eps: float = 1e-6):
        super().__init__()
        assert dim % group_size == 0, (dim, group_size)
        self.dim, self.group_size, self.eps = dim, group_size, eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xf = x.float().view(*shape[:-1], -1, self.group_size)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y.reshape(shape) * self.weight).to(x.dtype)


class _SelectiveGate(nn.Module):
    def __init__(self, dim: int, group_size: int = 2048, bottleneck: int = 512):
        super().__init__()
        self.norm_a = _GroupedRMSNorm(dim, group_size=group_size)
        self.norm_b = _GroupedRMSNorm(dim, group_size=group_size)
        self.fc1 = nn.Linear(dim * 2, bottleneck, bias=True, dtype=torch.float32)
        self.fc2 = nn.Linear(bottleneck, dim, bias=True, dtype=torch.float32)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dt = a.dtype
        inp = torch.cat([self.norm_a(a), self.norm_b(b)], dim=-1)
        h = F.silu(F.linear(inp, self.fc1.weight.to(dt), self.fc1.bias.to(dt)))
        out = F.linear(h, self.fc2.weight.to(dt), self.fc2.bias.to(dt))
        return torch.sigmoid(out.float()).to(dt)


# --------------------------------------------------------------------------------------
# virtual layer expansion
# --------------------------------------------------------------------------------------
class _OnlineLoRAHook(nn.Module):
    """CUDA-Graph-safe residual LoRA slice hook when base weight is packed 4-bit."""

    def __init__(self, row0: int, a_mat: torch.Tensor, b_mat: torch.Tensor, scale: float):
        super().__init__()
        self.row0 = int(row0)
        self.scale = float(scale)
        self.register_buffer("a_t", a_mat.t().contiguous().to(torch.bfloat16))
        self.register_buffer("b_t", b_mat.t().contiguous().to(torch.bfloat16))
        self.n = int(b_mat.shape[0])

    def apply_to(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        delta = (x.to(torch.bfloat16) @ self.a_t) @ self.b_t
        if self.scale != 1.0:
            delta = delta * self.scale
        out[..., self.row0 : self.row0 + self.n].add_(delta.to(out.dtype))
        return out


def _attach_online_lora(mod: nn.Module, row0: int, A: torch.Tensor, B: torch.Tensor, scale: float) -> None:
    hooks = getattr(mod, "_loopus_online_loras", None)
    if hooks is None:
        hooks = nn.ModuleList()
        mod._loopus_online_loras = hooks
        orig_fwd = mod.forward

        def wrapped_fwd(x, *args, **kwargs):
            res = orig_fwd(x, *args, **kwargs)
            out = res[0] if isinstance(res, tuple) else res
            for h in mod._loopus_online_loras:
                h.apply_to(x, out)
            return res

        mod.forward = wrapped_fwd
    hooks.append(_OnlineLoRAHook(row0, A, B, scale).to(A.device))


def _shallow_module(m: nn.Module) -> nn.Module:
    """New module shell: same parameters/buffers/submodules, isolated registration maps."""
    c = copy.copy(m)
    c._parameters = dict(getattr(m, "_parameters", {}))
    c._buffers = dict(getattr(m, "_buffers", {}))
    c._modules = dict(getattr(m, "_modules", {}))
    c._non_persistent_buffers_set = set(getattr(m, "_non_persistent_buffers_set", ()))
    # hooks are re-entrant registration state, not weights: never share them
    c._forward_hooks = collections.OrderedDict()
    c._forward_pre_hooks = collections.OrderedDict()
    c._backward_hooks = collections.OrderedDict()
    c._backward_pre_hooks = collections.OrderedDict()
    c._state_dict_hooks = collections.OrderedDict()
    c._state_dict_pre_hooks = collections.OrderedDict()
    c._load_state_dict_pre_hooks = collections.OrderedDict()
    if getattr(c, "_hc_norms", None) is not None:
        c._hc_norms = None
    return c


def _clone_layer(layer: nn.Module, old_id: int, new_id: int) -> nn.Module:
    """Weight-sharing clone whose `layer_id` is `new_id` on every module that carries one.

    Only the shells along the layer_id chain are copied (decoder layer -> linear_attn /
    mlp -> RadixLinearAttention / RadixAttention); every other module stays shared, so the
    VRAM cost is module objects only.
    """
    def rec(m: nn.Module) -> nn.Module:
        c = _shallow_module(m)
        for name, sub in list(c._modules.items()):
            if isinstance(sub, nn.Module) and getattr(sub, "layer_id", None) == old_id:
                c._modules[name] = rec(sub)
        if getattr(c, "layer_id", None) == old_id:
            c.layer_id = new_id
        return c

    return rec(layer)


def loop_geometry(config) -> Optional[dict]:
    lc = getattr(config, "loop_config", None)
    if not lc:
        return None
    return {
        "physical": int(lc.get("physical_layers", config.num_hidden_layers)),
        "start": int(lc["start"]),
        "end": int(lc["end"]),
        "k": int(lc["k"]),
    }


def _expand_layers(model, g: dict) -> int:
    phys, ls, le, k = g["physical"], g["start"], g["end"], g["k"]
    core_len = le - ls + 1
    virt = phys + (k - 1) * core_len
    layers = list(model.layers)
    if len(layers) != phys:
        raise RuntimeError(
            f"[LoopUS] expected {phys} physical layers, found {len(layers)}; "
            f"loop_config={g} does not match the checkpoint")
    new: List[nn.Module] = list(layers[:ls])
    for p in range(k):
        for i in range(core_len):
            lid = ls + i
            new.append(layers[lid] if p == 0
                       else _clone_layer(layers[lid], lid, ls + p * core_len + i))
    for i in range(le + 1, phys):
        new.append(_clone_layer(layers[i], i, i + (k - 1) * core_len))
    if len(new) != virt:
        raise RuntimeError(f"[LoopUS] expansion made {len(new)} layers, expected {virt}")
    model.layers = nn.ModuleList(new)
    # keep the stage range in sync (single-GPU only; PP is rejected earlier)
    if hasattr(model, "_end_layer"):
        model._end_layer = virt
    else:
        try:
            model.end_layer = virt
        except Exception:
            pass
    return virt


def qsa_layer_ids(model) -> List[int]:
    from sglang.srt.layers.radix_attention import RadixAttention
    out = []
    for i, l in enumerate(model.layers):
        a = getattr(l, "attn", None)
        if isinstance(a, RadixAttention):
            out.append(i)
    return out


def gdn_layer_count(model) -> int:
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
    return sum(1 for m in model.modules() if isinstance(m, Qwen3_5GatedDeltaNet))


class Qwen4LoopUSRuntime(nn.Module):
    def __init__(self, path: str, hidden_size: int, hc_count: int, device,
                 num_passes: Optional[int] = None):
        super().__init__()
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg, sd = ck["config"], ck["state_dict"]
        self.loop_start = int(cfg["loop_start"])
        self.loop_end = int(cfg["loop_end"])
        self.core_len = self.loop_end - self.loop_start + 1
        self.max_loops = int(cfg["max_loops"])
        k = loop_k() if num_passes is None else num_passes
        self.num_passes = max(1, min(k, self.max_loops))
        self.lora_scale = float(cfg["lora_alpha"]) / float(cfg["lora_r"])
        assert bool(cfg.get("share_lora_k1", True)), "weight merge requires share_lora_k1=True"
        assert hidden_size * hc_count == hidden_size * 4, (hidden_size, hc_count)

        hc_hidden = hidden_size * hc_count
        bn = int(cfg["gate_bottleneck"])
        self.in_gate = _SelectiveGate(hc_hidden, group_size=hidden_size, bottleneck=bn)
        self.out_gate = _SelectiveGate(hc_hidden, group_size=hidden_size, bottleneck=bn)
        self.step_embed = nn.Embedding(self.max_loops, hc_hidden, dtype=torch.float32)
        self.in_gate.load_state_dict(
            {k_[len("in_gate."):]: v for k_, v in sd.items() if k_.startswith("in_gate.")}, strict=True)
        self.out_gate.load_state_dict(
            {k_[len("out_gate."):]: v for k_, v in sd.items() if k_.startswith("out_gate.")}, strict=True)
        self.step_embed.weight.data.copy_(sd["step_embed.weight"])
        self.to(device=device)
        self._lora: Dict[str, torch.Tensor] = {
            k_: v for k_, v in sd.items() if k_.startswith("base.model.layers.")
        }

    def virtual_core_ids(self) -> List[int]:
        return [self.loop_start + p * self.core_len + i
                for p in range(self.num_passes) for i in range(self.core_len)]

    @torch.no_grad()
    def merge_core_lora_into_bf16_layers(self, layers) -> int:
        """Merge the shared core LoRA into the p=0 modules (all passes alias them)."""
        merged = 0

        def add_delta(m, row0: int, key: str):
            w = m.weight
            sc = getattr(m, "weight_scale", None)
            A = self._lora[f"{key}.lora_A"].to(w.device, torch.float32)
            B = self._lora[f"{key}.lora_B"].to(w.device, torch.float32)
            d = (B @ A) * self.lora_scale
            n = d.shape[0]
            if w.dtype == torch.bfloat16:
                w.data[row0: row0 + n].add_(d.to(torch.bfloat16))
                return
            if w.dtype == torch.int8 and sc is not None:
                rows = slice(row0, row0 + n)
                wdeq = w.data[rows].float() * sc.data[rows].float()
                wdeq = wdeq + d
                amax = wdeq.abs().amax(dim=1, keepdim=True)
                ns = (amax / 127.0).clamp(min=1e-8)
                w.data[rows] = torch.round(wdeq / ns).clamp(-127, 127).to(torch.int8)
                sc.data[rows] = ns.to(sc.data.dtype)
                return
            if w.dtype in (torch.int32, torch.uint8):
                _attach_online_lora(m, row0, A, B, self.lora_scale)
                return
            raise RuntimeError(
                f"LoopUS merge unsupported weight for {key}: dtype={w.dtype} "
                f"scale={None if sc is None else sc.dtype}")

        for lid in range(self.loop_start, self.loop_end + 1):
            layer = layers[lid]
            p = f"base.model.layers.{lid}"
            se = layer.mlp.shared_expert
            inter = self._lora[f"{p}.mlp.shared_expert.gate_proj.lora_B"].shape[0]
            add_delta(se.gate_up_proj, 0, f"{p}.mlp.shared_expert.gate_proj")
            add_delta(se.gate_up_proj, inter, f"{p}.mlp.shared_expert.up_proj")
            add_delta(se.down_proj, 0, f"{p}.mlp.shared_expert.down_proj")
            merged += 3
            if hasattr(layer, "linear_attn"):
                qkv = self._lora[f"{p}.linear_attn.in_proj_qkv.lora_B"].shape[0]
                add_delta(layer.linear_attn.in_proj_qkvz, 0, f"{p}.linear_attn.in_proj_qkv")
                add_delta(layer.linear_attn.in_proj_qkvz, qkv, f"{p}.linear_attn.in_proj_z")
                add_delta(layer.linear_attn.out_proj, 0, f"{p}.linear_attn.out_proj")
                merged += 3
            else:
                q = self._lora[f"{p}.self_attn.q_proj.lora_B"].shape[0]
                kk = self._lora[f"{p}.self_attn.k_proj.lora_B"].shape[0]
                add_delta(layer.qkv_proj, 0, f"{p}.self_attn.q_proj")
                add_delta(layer.qkv_proj, q, f"{p}.self_attn.k_proj")
                add_delta(layer.qkv_proj, q + kk, f"{p}.self_attn.v_proj")
                add_delta(layer.o_proj, 0, f"{p}.self_attn.o_proj")
                merged += 4
        self._lora.clear()
        logger.info("[LoopUS] merged %d BF16 core LoRA deltas into L%d..L%d (scale=%.2f)",
                    merged, self.loop_start, self.loop_end, self.lora_scale)
        return merged


def inspect_merge(model, rt: Qwen4LoopUSRuntime) -> List[str]:
    missing = []
    for lid in range(rt.loop_start, rt.loop_end + 1):
        layer = model.layers[lid]
        if not hasattr(layer, "mlp") or not hasattr(layer.mlp, "shared_expert"):
            missing.append(
                f"L{lid}:mlp.shared_expert (pass --disable-shared-experts-fusion: the LoopUS "
                f"shared-expert LoRA can only be merged when it is a separate BF16 module)")
            continue
        if hasattr(layer, "linear_attn"):
            for a in ("in_proj_qkvz", "out_proj"):
                if not hasattr(layer.linear_attn, a):
                    missing.append(f"L{lid}:linear_attn.{a}")
        else:
            for a in ("qkv_proj", "o_proj"):
                if not hasattr(layer, a):
                    missing.append(f"L{lid}:{a}")
    return missing


def _fix_fused_in_proj_cache(model, rt: Qwen4LoopUSRuntime) -> int:
    """Every virtual core layer has its own fused in_proj cache after finalize; the merge
    makes those stale, so drop the ones that no longer alias their own qkvz weight."""
    fixed = 0
    for lid in rt.virtual_core_ids():
        layer = model.layers[lid]
        attn = getattr(layer, "linear_attn", None)
        if attn is None:
            continue
        fused = getattr(attn, "_fused_in_proj_weight", None)
        if fused is None:
            continue
        w = attn.in_proj_qkvz.weight
        base, n = fused.data_ptr(), fused.numel() * fused.element_size()
        if not (base <= w.data_ptr() < base + n):
            attn._fused_in_proj_weight = None
            fixed += 1
    if fixed:
        logger.info("[LoopUS] dropped %d stale fused in_proj caches (rebuilt on first forward)", fixed)
    return fixed


def _graph_safe(hidden_states: torch.Tensor) -> torch.Tensor:
    """Detach the loop's h0/h_prev from the residual stream's live buffers.

    `_widen` returns the incoming tensor as-is when it is already widened, so h0 would
    alias the residual buffer that later layers legitimately reuse -- under CUDA graph
    replay (no Python) that alias silently changes the value the gates read.  Decode
    tensors are [<=64, 8192], so the copy is a few hundred KB; prefill keeps the alias
    (it runs eager, and a 134 MB copy per chunk is not worth it).
    """
    if hidden_states.shape[0] <= 64:
        return hidden_states.clone()
    return hidden_states


def _disable_moe_dual_stream(model, disable: bool = True) -> int:
    """Kill the capture-only MoE dual-stream path (SGLang #51990).

    `Qwen2MoeSparseMoeBlock.forward` takes `forward_normal_dual_stream` **only when
    `get_is_capture_mode()`** is true: the shared expert runs on the current stream while
    the routed experts run on `alt_stream`, and both read the same `hidden_states`.  If the
    routed-expert runner reads-overwrites that buffer (in-place per-token int8 quant / the
    Triton runner's inplace), the other stream races and ~20% of graph replays consume
    dirty activations.  Eager mode is always single-stream, which is exactly why the fault
    only appears with decode CUDA graphs.  Dropping `alt_stream` removes the race.
    """
    if not disable:
        return 0
    only_moe = os.environ.get("SGLANG_QWEN4_ALT_STREAM_SCOPE", "all") == "moe"
    n_moe = n_gdn = 0
    for m in model.modules():
        if getattr(m, "alt_stream", None) is None:
            continue
        is_moe = hasattr(m, "experts")
        if only_moe and not is_moe:
            continue
        m.alt_stream = None
        if is_moe:
            n_moe += 1
        else:
            n_gdn += 1
    logger.info("[LoopUS] capture-only dual-stream disabled: %d MoE blocks + %d other "
                "modules (scope=%s; SGLang #51990 class of race)",
                n_moe, n_gdn, "moe" if only_moe else "all")
    return n_moe + n_gdn


def _widen(model, hidden_states: torch.Tensor) -> torch.Tensor:
    hc_dim = model.hc_count * model.hidden_size
    if hidden_states.shape[-1] == hc_dim:
        return hidden_states
    return model.layers[model.start_layer]._widen_streams(hidden_states)


def _install_forward() -> None:
    """Patch `Qwen4ExpModel.forward` at class level (keeps the VL wrapper intact)."""
    import sglang.srt.models.qwen4_exp as q4
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

    cls = q4.Qwen4ExpModel
    if getattr(cls, _MARK + "_fwd", False):
        return
    orig = cls.forward
    debug = os.environ.get("SGLANG_QWEN4_LOOPUS_DEBUG", "") == "1"

    def forward(self, input_ids, positions, forward_batch, inputs_embeds=None,
                pp_proxy_tensors=None):
        rt = getattr(self, "_qwen4_loopus", None)
        if (rt is None
                or pp_proxy_tensors is not None
                or not self.pp_group.is_first_rank
                or not self.pp_group.is_last_rank):
            return orig(self, input_ids, positions, forward_batch, inputs_embeds, pp_proxy_tensors)

        ls, core_len, k = rt.loop_start, rt.core_len, rt.num_passes
        core_lo = ls
        core_hi = ls + k * core_len            # exclusive: virtual core block
        coda_lo = core_hi

        hidden_states = (inputs_embeds if inputs_embeds is not None
                         else self.embed_tokens(input_ids))
        residual_batch.start(forward_batch)

        breakable = (self.has_ple and q4.is_in_breakable_cuda_graph()
                     and forward_batch.forward_mode.is_extend())
        ple_batch = None
        if breakable:
            ple_batch = q4._BreakablePLEBatch()
            q4._breakable_prepare_ple_batch(input_ids=input_ids, ngram_size=self.ple_ngram_size,
                                            ngram_eos_token_id=self.ple_ngram_eos_token_id,
                                            holder=ple_batch)
        elif self.has_ple:
            ple_batch = q4._prepare_ple_batch(input_ids=input_ids, forward_batch=forward_batch,
                                              ngram_size=self.ple_ngram_size,
                                              ngram_eos_token_id=self.ple_ngram_eos_token_id)
        aux = AuxHiddenStateList()
        normalized_input = None
        h0 = None
        h_prev = None

        def run(i, hidden_states, normalized_input, next_norm):
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                nxt_ple = self.layers[i + 1].ple
                if nxt_ple is not None:
                    if breakable:
                        q4._breakable_ple_prefetch(ple=nxt_ple, batch=ple_batch)
                    else:
                        nxt_ple.start_prefetch(batch=ple_batch, forward_batch=forward_batch)
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(normalized_input, next_norm) as norms,
            ):
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux if getattr(layer, "_is_layer_to_capture", False) else None
                    ),
                )
            return hidden_states, norms.output

        def std_next_norm(i):
            if i + 1 >= self.end_layer:
                return self.hyper_connection_mixer.hc_norm if self.pp_group.is_last_rank else None
            nxt = self.layers[i + 1]
            return None if nxt.ple is not None else nxt.attn_hyper_connection.hc_norm

        for i in range(self.start_layer, self.end_layer):
            in_core = core_lo <= i < core_hi
            if in_core:
                off = i - core_lo
                p, j = divmod(off, core_len)
                last = j == core_len - 1
                if j == 0:
                    # reference: h0 captured once, before the step embedding of pass 0
                    if p == 0:
                        h0 = _graph_safe(_widen(self, hidden_states))
                        h_in = h0 + rt.step_embed.weight[0].to(h0.dtype)
                    else:
                        g_in = rt.in_gate(h0, h_prev)
                        h_in = h0 + g_in * (h_prev - h0) + rt.step_embed.weight[p].to(h0.dtype)
                    if debug:
                        logger.info("[LoopUS] pass %d h0=%s h_in=%s", p, tuple(h0.shape),
                                    tuple(h_in.shape))
                    hidden_states = residual_batch.set_written(h_in, forward_batch)
                    normalized_input = None
                next_norm = None if last else self.layers[i + 1].attn_hyper_connection.hc_norm
            else:
                p, last = -1, False
                next_norm = std_next_norm(i)

            hidden_states, normalized_input = run(i, hidden_states, normalized_input, next_norm)

            if in_core and last:
                u_k = _graph_safe(hidden_states)
                if p == 0:
                    h_prev = u_k
                else:
                    g_out = rt.out_gate(h_prev, u_k)
                    h_prev = h_prev + g_out * (u_k - h_prev)
                hidden_states = residual_batch.set_written(h_prev, forward_batch)
                normalized_input = None

        if coda_lo >= self.end_layer:
            hidden_states = residual_batch.set_written(h_prev, forward_batch)
            normalized_input = None

        if breakable:
            q4._breakable_commit_ple_batch(batch=ple_batch)
        else:
            q4._commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)

        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch,
            q4._MixStreams(self.hyper_connection_mixer, normalized_input))
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states
        if len(aux) == 0:
            return hidden_states
        return hidden_states, aux

    cls._loopus_orig_forward = orig
    cls.forward = forward
    setattr(cls, _MARK + "_fwd", True)
    logger.info("[LoopUS] Qwen4ExpModel.forward patched (virtual-layer schedule)")


def _find_inner_model(root):
    from sglang.srt.models.qwen4_exp import Qwen4ExpModel
    cands = [m for m in root.modules()
             if isinstance(m, Qwen4ExpModel) and getattr(m, "layers", None) is not None]
    cands.sort(key=lambda m: -len(m.layers))
    return cands[0] if cands else None


def install(root) -> Optional[Qwen4LoopUSRuntime]:
    """Merge the core LoRA, sanity-check the geometry, then install the loop forward."""
    path = ckpt_path()
    if path is None:
        return None
    if getattr(root, "_qwen4_loopus", None) is not None:
        return root._qwen4_loopus
    inner = _find_inner_model(root)
    if inner is None:
        logger.warning("[LoopUS] no Qwen4ExpModel found under %s; not installing", type(root).__name__)
        return None
    if len(inner.layers) <= 40:
        logger.info("[LoopUS] skipping model with %d layers (MTP/nextn draft)", len(inner.layers))
        return None
    device = next(inner.parameters()).device
    rt = Qwen4LoopUSRuntime(path, inner.hidden_size, inner.hc_count, device)
    # _SelectiveGate used to cast fc1/fc2 to activation dtype on every forward;
    # convert once after rt is constructed.
    for m in rt.modules():
        if isinstance(m, _SelectiveGate):
            m.fc1.to(torch.bfloat16)
            m.fc2.to(torch.bfloat16)
    g = loop_geometry(inner.config)
    if g is None or g["k"] <= 1:
        raise RuntimeError("[LoopUS] config has no loop_config with k>1; refusing to run "
                           "K passes on shared KV slots (see prepare_loop_model.py)")
    if g["k"] != rt.num_passes:
        raise RuntimeError(f"[LoopUS] config loop_config.k={g['k']} but SGLANG_QWEN4_LOOP_K="
                           f"{rt.num_passes}; the expanded stack and the schedule must agree")
    attn_ids = qsa_layer_ids(inner)
    expect_attn = 4 * (g["k"] + 1) + 2  # every 4th virtual layer: 18 for K=3
    logger.info("[LoopUS] virtual stack: %d layers, core=%d..%d (%d passes x %d), coda=%d..%d",
                len(inner.layers), rt.loop_start, rt.loop_start + g["k"] * rt.core_len - 1,
                g["k"], rt.core_len, rt.loop_start + g["k"] * rt.core_len, len(inner.layers) - 1)
    logger.info("[LoopUS] QSA layers=%d (expect %d) ids=%s", len(attn_ids), expect_attn, attn_ids)
    if len(attn_ids) != expect_attn:
        raise RuntimeError(f"[LoopUS] expected {expect_attn} QSA layers on the paged KV pool, "
                           f"got {len(attn_ids)}: the virtual stack and the KV pool disagree")
    missing = inspect_merge(inner, rt)
    if missing:
        raise RuntimeError(f"[LoopUS] merge targets missing: {missing[:8]}")
    if os.environ.get("SGLANG_QWEN4_LOOPUS_MERGE", "1") != "0":
        rt.merge_core_lora_into_bf16_layers(inner.layers)
        _fix_fused_in_proj_cache(inner, rt)
    _disable_moe_dual_stream(
        inner, disable=os.environ.get("SGLANG_QWEN4_MOE_DUAL_STREAM", "0") != "1")
    inner._qwen4_loopus = rt
    root._qwen4_loopus = rt
    _install_forward()
    logger.info("[LoopUS] installed: K=%d core=L%d..L%d hidden=%d hc=%d gdn=%d",
                rt.num_passes, rt.loop_start, rt.loop_end, inner.hidden_size, inner.hc_count,
                gdn_layer_count(inner))
    return rt


# --------------------------------------------------------------------------------------
# import-time hooks
# --------------------------------------------------------------------------------------
def _patch_init() -> None:
    """Build only the physical stack, then expand it to the virtual stack."""
    import sglang.srt.models.qwen4_exp as q4

    cls = q4.Qwen4ExpModel
    if getattr(cls, _MARK + "_init", False):
        return
    orig = cls.__init__

    def __init__(self, config, quant_config=None, prefix="", is_nextn=False):
        g = None if is_nextn else loop_geometry(config)
        if g is None or g["k"] <= 1:
            orig(self, config, quant_config, prefix, is_nextn)
            return
        pp = None
        try:
            from sglang.srt.runtime_context import get_parallel
            pp = get_parallel().pp_size
        except Exception:
            pp = 1
        if pp and pp > 1:
            raise RuntimeError("[LoopUS] virtual-layer expansion supports a single "
                               "pipeline stage only")
        phys = g["physical"]
        virt = int(config.num_hidden_layers)
        layer_types = list(getattr(config, "layer_types", []) or [])
        config.num_hidden_layers = phys
        if layer_types:
            config.layer_types = layer_types[:phys]
        try:
            orig(self, config, quant_config, prefix, is_nextn)
        finally:
            config.num_hidden_layers = virt
            if layer_types:
                config.layer_types = layer_types
        n = _expand_layers(self, g)
        logger.info("[LoopUS] expanded %d physical layers -> %d virtual layers "
                    "(core %d..%d x%d)", phys, n, g["start"], g["end"], g["k"])

    cls.__init__ = __init__
    setattr(cls, _MARK + "_init", True)
    logger.info("[LoopUS] Qwen4ExpModel.__init__ patched (virtual-layer expansion)")


def _patch_load_weights() -> None:
    """Load physical coda tensors into their virtual ids (28..39 -> 60..71 for K=3)."""
    import sglang.srt.models.qwen4_exp as q4

    G = q4.Qwen4ExpForConditionalGeneration
    if getattr(G, _MARK, False):
        return
    orig = G.load_weights

    def _mapped(weights, g):
        phys, le, core_len, k = g["physical"], g["end"], g["end"] - g["start"] + 1, g["k"]
        shift = (k - 1) * core_len
        for item in weights:
            try:
                name, w = item
            except Exception:
                yield item
                continue
            m = _LAYER_RE.search(name)
            if m:
                lid = int(m.group(2))
                if le < lid < phys:
                    name = name.replace(f"layers.{lid}.", f"layers.{lid + shift}.", 1)
            yield name, w

    def load_weights(self, weights):
        cfg = getattr(self, "config", None)
        tc = getattr(cfg, "text_config", cfg)
        g = loop_geometry(tc) if tc is not None else None
        if g is not None and g["k"] > 1:
            weights = _mapped(weights, g)
        out = orig(self, weights)
        try:
            install(self)
        except Exception:
            logger.exception("[LoopUS] install failed")
            raise
        try:
            from sglang.srt.models.qwen4_fast_int8 import apply_all, patch_mtp_class
            patch_mtp_class()
            apply_all(self)
        except Exception:
            logger.exception("[fast_int8] in-place quantization failed")
        return out

    G.load_weights = load_weights
    setattr(G, _MARK, True)
    logger.info("[LoopUS] load_weights hook armed (coda names remapped, install after load)")


def install_loader_hook() -> None:
    """Called from the `qwen4_exp.py` footer at import time (no-op without the env)."""
    if ckpt_path() is None:
        return
    _use_shim = True
    try:
        import flash_attn as _fa
        _fa_file = getattr(_fa, "__file__", "") or ""
        if "shim" not in _fa_file and hasattr(_fa, "flash_attn_varlen_func"):
            logger.info("[QSA-FA2] real flash_attn %s verified at %s", getattr(_fa, "__version__", "?"), _fa_file)
            _use_shim = False
    except Exception:
        pass
    if _use_shim:
        try:
            from sglang.srt.models.qwen4_qsa_sdpa import install as install_qsa_shim
            install_qsa_shim()
        except Exception:
            logger.exception("[LoopUS] QSA SDPA shim not installed")
    _patch_init()
    _patch_load_weights()
