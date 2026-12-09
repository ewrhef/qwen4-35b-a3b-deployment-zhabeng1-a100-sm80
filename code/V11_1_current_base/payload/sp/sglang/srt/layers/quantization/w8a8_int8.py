from __future__ import annotations

import ctypes
import logging
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, cast

import torch
from torch.nn.parameter import Parameter

from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.parameter import ChannelQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_host_cpu_arm64,
    use_intel_amx_backend,
)
from sglang.srt.utils.patch_torch import register_fake_if_exists

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

_is_cuda = is_cuda()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_cpu_arm64 = is_host_cpu_arm64()

if _is_cuda:
    from sgl_kernel import int8_scaled_mm

    @register_fake_if_exists("sgl_kernel::int8_scaled_mm")
    def _int8_scaled_mm_abstract(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias=None,
    ):
        M = mat_a.shape[-2]
        N = mat_b.shape[-1]
        return mat_a.new_empty((M, N), dtype=out_dtype)


logger = logging.getLogger(__name__)

# Virtual Loop layers are shallow clones that share the same checkpoint
# Parameter objects.  Pack once per unique physical expert tensor and let all
# virtual layers alias the same W4 storage (otherwise 56 virtual layers would
# hold 56 separate 0.4 GiB W4 copies).
_W4_PACK_CACHE = {}

def _qwen4_w4a8_helpers():
    from sglang.srt.models.qwen4_w4a8 import (
        get_prefill_scratch,
        pack_int8_or_bf16_to_w4g64,
        unpack_layer,
    )
    return get_prefill_scratch, pack_int8_or_bf16_to_w4g64, unpack_layer


class W8A8Int8Config(QuantizationConfig):
    """Config class for W8A8 Quantization.

    - Weight: static, per-channel, symmetric
    - Activation: dynamic, per-token, symmetric
    """

    def __init__(self, quant_config: Dict[str, Any] = {}):
        super().__init__()
        self.quant_description = quant_config
        self.is_dynamic = quant_config.get("is_dynamic", False)
        ignore = cast(List[str], quant_config.get("ignore", []))
        self.ignore = ignore if ignore is not None else []
        packed_modules_mapping = quant_config.get("packed_modules_mapping", {})
        self.packed_modules_mapping = (
            packed_modules_mapping if packed_modules_mapping is not None else {}
        )

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_name(self) -> str:
        return "w8a8_int8"

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        filenames = []
        return filenames

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> W8A8Int8Config:
        return cls(config)

# >>> w8a8_int8 mixed-precision get_quant_method (qwen4 int8 patch) >>>
    def get_quant_method(self, layer, prefix):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedFusedMoEMethod,
            UnquantizedLinearMethod,
        )

        # KV-cache quant is decided by --kv-cache-dtype, not by this weight scheme.  Must be
        # handled before the ignore check: attention prefixes match the checkpoint's ignore
        # list, and UnquantizedLinearMethod has the wrong create_weights signature for it.
        if isinstance(layer, RadixAttention):
            return BaseKVCacheMethod(self)

        if should_ignore_layer(
            prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            if isinstance(layer, FusedMoE):
                return UnquantizedFusedMoEMethod()
            return UnquantizedLinearMethod()

        if isinstance(layer, LinearBase):
            return W8A8Int8LinearMethod(self)
        if isinstance(layer, FusedMoE):
            return W8A8Int8MoEMethod(self)
        return None

    def is_layer_skipped(
        self, prefix: str, fused_mapping: Mapping[str, List[str]] = MappingProxyType({})
    ):
        # adapted from vllm.model_executor.layers.quantization.utils.quant_utils.is_layer_skipped
        proj_name = prefix.split(".")[-1]
        if proj_name in fused_mapping:
            shard_prefixes = [
                prefix.replace(proj_name, shard_proj_name)
                for shard_proj_name in fused_mapping[proj_name]
            ]

            is_skipped = None
            for shard_prefix in shard_prefixes:
                is_shard_skipped = (
                    self.quant_description[shard_prefix + ".weight"] == "FLOAT"
                )

                if is_skipped is None:
                    is_skipped = is_shard_skipped
                elif is_shard_skipped != is_skipped:
                    raise ValueError(
                        f"Detected some but not all shards of {prefix} "
                        "are quantized. All shards of fused layers "
                        "to have the same precision."
                    )
        else:
            is_skipped = self.quant_description[prefix + ".weight"] == "FLOAT"

        assert is_skipped is not None
        return is_skipped

    def get_scaled_act_names(self) -> List[str]:
        return []


class W8A8Int8LinearMethod(LinearMethodBase):
    def __init__(self, quantization_config: W8A8Int8Config):
        self.quantization_config = quantization_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu:
            if _is_cpu_amx_available:
                _amx_process_weight_after_loading(layer, ["weight"])
            elif _is_cpu_arm64:
                layer.weight = Parameter(layer.weight.data, requires_grad=False)
            else:
                assert False, "W8A8Int8LinearMethod on CPU only works on AMX or Arm64"
        else:
            layer.weight = Parameter(layer.weight.t(), requires_grad=False)
        layer.weight_scale = Parameter(layer.weight_scale.data, requires_grad=False)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):

        weight_loader = extra_weight_attrs.get("weight_loader")
        self.logical_widths = output_partition_sizes

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes), input_size_per_partition, dtype=torch.int8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        if use_intel_amx_backend(layer) or _is_cpu_arm64:
            return torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
                x,
                layer.weight,
                layer.weight_scale,
                bias,
                x.dtype,
                True,  # is_vnni
            )
        x_q, x_scale = per_token_quant_int8(x)

        x_q_2d = x_q.view(-1, x_q.shape[-1])
        x_scale_2d = x_scale.view(-1, x_scale.shape[-1])
        output_shape = [*x_q.shape[:-1], layer.weight.shape[1]]

        output = int8_scaled_mm(
            x_q_2d,
            layer.weight,
            x_scale_2d,
            layer.weight_scale,
            out_dtype=x.dtype,
            bias=bias,
        )

        return output.view(output_shape)


class W8A8Int8MoEMethod(FusedMoEMethodBase):
    """MoE method for INT8.
    Supports loading INT8 checkpoints with static weight scale and
    dynamic/static activation scale.
    Also supports loading quantized FP16/BF16 model checkpoints with dynamic
    activation scaling. The weight scaling factor will be initialized after
    the model weights are loaded.
    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config: W8A8Int8Config):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        # WEIGHTS
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
        )

        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        w13_input_scale = None
        layer.register_parameter("w13_input_scale", w13_input_scale)

        w2_input_scale = None
        layer.register_parameter("w2_input_scale", w2_input_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
        else:
            layer.w13_weight = Parameter(layer.w13_weight, requires_grad=False)
            layer.w2_weight = Parameter(layer.w2_weight, requires_grad=False)
        layer.w13_weight_scale = Parameter(
            layer.w13_weight_scale.data, requires_grad=False
        )
        layer.w2_weight_scale = Parameter(
            layer.w2_weight_scale.data, requires_grad=False
        )
        if os.environ.get("QWEN4_W4A8_EXPERTS", "0") == "1":
            try:
                self._pack_w4a8(layer)
            except Exception:
                logger.exception("[w4a8] pack failed; keeping INT8 expert path")
        import os as _os
        if _os.environ.get("MOE_DP4A_M1", "0") == "1" and not getattr(layer, "_w4a8_packed", False):
            try:
                self._v3_buffers(layer, layer.w13_weight.device)
            except Exception as _e:
                print("[dp4a] prealloc failed:", _e)
        try:
            from sglang.srt.models.qwen4_humming_moe import humming_mode, maybe_prepare_humming_layer
            if humming_mode() != "off" and not getattr(layer, "_w4a8_packed", False):
                maybe_prepare_humming_layer(layer, getattr(self, "moe_runner_config", None))
        except Exception as _he:
            logger.info("[humming-moe] prepare skipped: %s", _he)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        if getattr(layer, "_w4a8_packed", False):
            return self._prefill_quant_info(layer)
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            use_int8_w8a8=True,
            per_channel_quant=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
        )

    # ---- A100 SM80 Group-64 W4A8 routed experts (qwen4_sm80_ops_v5.so) ----
    def _pack_w4a8(self, layer):
        if getattr(layer, "_w4a8_packed", False):
            return
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        s13 = layer.w13_weight_scale.data
        s2 = layer.w2_weight_scale.data
        if not w13.is_contiguous():
            w13 = w13.contiguous()
        if not w2.is_contiguous():
            w2 = w2.contiguous()
        key = (int(w13.data_ptr()), int(w2.data_ptr()), tuple(w13.shape), tuple(w2.shape))
        cached = _W4_PACK_CACHE.get(key)
        was_cached = cached is not None
        get_prefill_scratch, pack_int8_or_bf16_to_w4g64, _ = _qwen4_w4a8_helpers()
        if cached is None:
            w13u, g13, r13 = pack_int8_or_bf16_to_w4g64(w13, s13)
            w2u, g2, r2 = pack_int8_or_bf16_to_w4g64(w2, s2)
            cached = (w13u, g13, r13, w2u, g2, r2)
            _W4_PACK_CACHE[key] = cached
        else:
            w13u, g13, r13, w2u, g2, r2 = cached
        E, R13, K2 = w13u.shape
        R2, I2 = w2u.shape[1], w2u.shape[2]
        layer.w13_u4 = Parameter(w13u, requires_grad=False)
        layer.w2_u4 = Parameter(w2u, requires_grad=False)
        layer.w13_gs = g13
        layer.w2_gs = g2
        layer.w13_rs = r13
        layer.w2_rs = r2
        layer._w4a8_packed = True
        # Release the INT8 originals now; the KV pool is allocated after load.
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            if hasattr(layer, name):
                delattr(layer, name)
        get_prefill_scratch(w13.device, E, R13, K2 * 2, R2, I2 * 2)
        # Packing creates large transient fp32 blocks; return them before KV
        # allocation instead of letting the caching allocator hold ~10 GiB.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        logger.info(
            "[w4a8] packed layer %s: w13 %s -> %s, w2 %s -> %s%s",
            getattr(layer, "layer_id", "?"),
            tuple(w13.shape), tuple(w13u.shape), tuple(w2.shape), tuple(w2u.shape),
            " (shared)" if was_cached else "",
        )

    def _w4a8_buffers(self, layer):
        buf = getattr(layer, "_w4a8_buf", None)
        if buf is None:
            dev = layer.w13_u4.device
            K = layer.w13_u4.shape[2] * 2
            I = layer.w2_u4.shape[2] * 2
            buf = {
                "xq": torch.empty((32, K), dtype=torch.int8, device=dev),
                "xs": torch.empty((32, K // 64), dtype=torch.float32, device=dev),
                "h": torch.empty((32 * 8, I), dtype=torch.bfloat16, device=dev),
                "out": torch.empty((32, K), dtype=torch.bfloat16, device=dev),
            }
            layer._w4a8_buf = buf
        return buf

    def _apply_w4a8(self, layer, x, topk_output):
        import torch
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.models.qwen4_w4a8 import _lib

        M = int(x.shape[0])
        xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        if not xb.is_contiguous():
            xb = xb.contiguous()
        ti = topk_output.topk_ids
        tw = topk_output.topk_weights
        if ti.dim() > 1:
            ti = ti.reshape(-1)
        if tw.dim() > 1:
            tw = tw.reshape(-1)
        if not ti.is_contiguous():
            ti = ti.contiguous()
        if not tw.is_contiguous():
            tw = tw.contiguous()
        buf = self._w4a8_buffers(layer)
        rc = _lib().moe_w4a8_g64_smallm_forward(
            ctypes.c_void_p(xb.data_ptr()),
            ctypes.c_void_p(layer.w13_u4.data_ptr()),
            ctypes.c_void_p(layer.w13_gs.data_ptr()),
            ctypes.c_void_p(layer.w2_u4.data_ptr()),
            ctypes.c_void_p(layer.w2_gs.data_ptr()),
            ctypes.c_void_p(ti.data_ptr()), ctypes.c_void_p(tw.data_ptr()),
            ctypes.c_void_p(buf["xq"].data_ptr()), ctypes.c_void_p(buf["xs"].data_ptr()),
            ctypes.c_void_p(buf["h"].data_ptr()), ctypes.c_void_p(buf["out"].data_ptr()),
            M, int(ti.dtype == torch.int64), int(tw.dtype == torch.bfloat16),
            ctypes.c_void_p(torch.cuda.current_stream(xb.device).cuda_stream))
        if rc != 0:
            raise RuntimeError("moe_w4a8_g64_smallm_forward rc=%d" % rc)
        return StandardCombineInput(hidden_states=buf["out"][:M])

    def _prefill_quant_info(self, layer):
        get_prefill_scratch, _, unpack_layer = _qwen4_w4a8_helpers()
        scratch = get_prefill_scratch(
            layer.w13_u4.device,
            layer.w13_u4.shape[0], layer.w13_u4.shape[1], layer.w13_u4.shape[2] * 2,
            layer.w2_u4.shape[1], layer.w2_u4.shape[2] * 2,
        )
        unpack_layer(layer, scratch)
        return TritonMoeQuantInfo(
            w13_weight=scratch["w13"],
            w2_weight=scratch["w2"],
            use_int8_w8a8=True,
            per_channel_quant=True,
            w13_scale=scratch["w13_scale"],
            w2_scale=scratch["w2_scale"],
            a13_scale=None,
            a2_scale=None,
        )


    # ---- A100 SM80 __dp4a v3 small-M (1..8) fast path (qwen4_sm80_ops_v4.so) ----
    def _v3_lib(self):
        import ctypes
        lib = getattr(self, "_v3_so", None)
        if lib is None:
            so_path = os.environ.get("MOE_DP4A_SO", "").strip()
            if not so_path:
                so_path = "/opt/qwen4_sm80_ops_v11.so" if os.path.exists("/opt/qwen4_sm80_ops_v11.so") else "/opt/qwen4_sm80_ops_v10.so"
            lib = ctypes.CDLL(so_path)
            lib.moe_dp4a_smallm_forward.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            lib.moe_dp4a_smallm_forward.restype = ctypes.c_int
            self._v3_so = lib
        return lib

    def _v3_buffers(self, layer, device):
        import torch
        max_m = max(8, int(os.environ.get("MOE_DP4A_MAX_M", "8")))
        buf = getattr(layer, "_v3_buf", None)
        if buf is None or buf["xq"].shape[0] < max_m:
            buf = {
                "xq": torch.empty((max_m, 2048), dtype=torch.int8, device=device),
                "xs": torch.empty((max_m, 32), dtype=torch.float32, device=device),
                "h": torch.empty((max_m * 8, 512), dtype=torch.bfloat16, device=device),
                "hq": torch.empty((max_m * 8, 512), dtype=torch.int8, device=device),
                "hs": torch.empty((max_m * 8, 8), dtype=torch.float32, device=device),
                "out": torch.empty((max_m, 2048), dtype=torch.bfloat16, device=device),
                "w13s": layer.w13_weight_scale.reshape(-1).to(torch.float32).contiguous(),
                "w2s": layer.w2_weight_scale.reshape(-1).to(torch.float32).contiguous(),
            }
            layer._v3_buf = buf
        return buf

    def _apply_v3(self, layer, x, topk_output):
        import ctypes, torch
        M = int(x.shape[0])
        ti = topk_output.topk_ids
        tw = topk_output.topk_weights
        if ti.dim() > 1:
            ti = ti.reshape(-1)
        if tw.dim() > 1:
            tw = tw.reshape(-1)
        ids_i64 = ti.dtype == torch.int64
        tw_bf16 = tw.dtype == torch.bfloat16
        if not ti.is_contiguous():
            ti = ti.contiguous()
        if not tw.is_contiguous():
            tw = tw.contiguous()
        buf = self._v3_buffers(layer, x.device)
        lib = self._v3_lib()
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.moe_dp4a_smallm_forward(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(layer.w13_weight.data_ptr()),
            ctypes.c_void_p(buf["w13s"].data_ptr()),
            ctypes.c_void_p(layer.w2_weight.data_ptr()),
            ctypes.c_void_p(buf["w2s"].data_ptr()),
            ctypes.c_void_p(ti.data_ptr()), ctypes.c_void_p(tw.data_ptr()),
            ctypes.c_void_p(buf["xq"].data_ptr()), ctypes.c_void_p(buf["xs"].data_ptr()),
            ctypes.c_void_p(buf["h"].data_ptr()), ctypes.c_void_p(buf["hq"].data_ptr()),
            ctypes.c_void_p(buf["hs"].data_ptr()), ctypes.c_void_p(buf["out"].data_ptr()),
            M, int(ids_i64), int(tw_bf16), ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError("moe_dp4a_smallm_forward rc=%d" % rc)
        return buf["out"][:M]

    def _ensure_v11_dispatch_cache(self):
        cache = getattr(self, "_v11_disp_cache", None)
        if cache is None:
            from sglang.srt.models.qwen4_humming_moe import run_humming_moe, select_backend_for_m_fast
            cache = {
                "run_humming": run_humming_moe,
                "select_fast": select_backend_for_m_fast,
                "dp4a_max_m": max(0, int(os.environ.get("MOE_DP4A_MAX_M", "8"))),
                "dp4a_m1": os.environ.get("MOE_DP4A_M1", "0") == "1",
                "dp4a_check": os.environ.get("MOE_DP4A_CHECK", "0") == "1",
                "w4a8_env": os.environ.get("QWEN4_W4A8_EXPERTS", "0") == "1",
            }
            self._v11_disp_cache = cache
        return cache

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        dc = self._ensure_v11_dispatch_cache()

        if dc["w4a8_env"] and getattr(layer, "_w4a8_packed", False):
            if (
                1 <= x.shape[0] <= 32
                and not self.moe_runner_config.apply_router_weight_on_input
                and float(getattr(self.moe_runner_config, "routed_scaling_factor", 1.0) or 1.0) == 1.0
            ):
                return self._apply_w4a8(layer, x, topk_output)
            return self.runner.run(dispatch_output, self._prefill_quant_info(layer))

        _dp4a_max_m = dc["dp4a_max_m"]
        _m = int(x.shape[0])
        _can_custom = (
            not self.moe_runner_config.apply_router_weight_on_input
            and float(getattr(self.moe_runner_config, "routed_scaling_factor", 1.0) or 1.0) == 1.0
        )
        _backend = dc["select_fast"](_m, layer, _dp4a_max_m)
        if _backend == "humming" and _can_custom and getattr(layer, "_q4_humming_ready", False):
            _hout = dc["run_humming"](layer, dispatch_output, self.moe_runner_config)
            if _hout is not None:
                return _hout
            _backend = "dp4a" if (1 <= _m <= _dp4a_max_m and dc["dp4a_m1"]) else "triton"

        if (
            _backend == "dp4a"
            and 1 <= _m <= _dp4a_max_m
            and dc["dp4a_m1"]
            and _can_custom
        ):
            xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            if not xb.is_contiguous():
                xb = xb.contiguous()
            out_dp = self._apply_v3(layer, xb, topk_output)
            if dc["dp4a_check"] and not torch.cuda.is_current_stream_capturing():
                try:
                    ref = self.runner.run(dispatch_output, self.get_triton_quant_info(layer)).hidden_states
                    cos = torch.nn.functional.cosine_similarity(out_dp.float().flatten(), ref.float().flatten(), dim=0).item()
                    md = (out_dp.float() - ref.float()).abs().max().item()
                    with open("/data/logs/dp4a_check.log", "a") as fh:
                        fh.write("layer=%s M=%d cos=%.6f maxdiff=%.5f\n" % (getattr(layer, "layer_id", "?"), x.shape[0], cos, md))
                except Exception as e:
                    with open("/data/logs/dp4a_check.log", "a") as fh:
                        fh.write("check-fail %s\n" % e)
            return StandardCombineInput(hidden_states=out_dp)


        if use_intel_amx_backend(layer) or _is_cpu_arm64:
            from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

            topk_weights, topk_ids, _ = topk_output
            topk_ids = topk_ids.int()
            x, topk_weights = apply_topk_weights_cpu(
                self.moe_runner_config.apply_router_weight_on_input, topk_weights, x
            )
            output = torch.ops.sgl_kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                False,  # inplace See [Note] inplace should be False in fused_experts.
                CPUQuantMethod.INT8_W8A8,
                layer.w13_weight_scale,  # w1_scale
                layer.w2_weight_scale,  # w2_scale
                None,  # w1_zp
                None,  # w2_zp
                None,  # block_size
                None,  # w1 bias
                None,  # w3 bias
                None,  # alpha
                None,  # limit
                True,  # is_vnni
                self.moe_runner_config.activation,  # activation
            )
            return StandardCombineInput(hidden_states=output)

        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)
