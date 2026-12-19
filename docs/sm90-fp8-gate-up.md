# SM90 block-FP8 Gate/Up and clamped SwiGLU

`deep_gemm.sm90_fp8_gate_up(out, x, w, sx, sw, round_silu=True)` writes the local BF16
input of the GLM dense FFN down projection. The caller owns the down projection and
any tensor-parallel reduction. The kernel clamps gate at 10 and up to [-10, 10].
By default SiLU is rounded to BF16 before multiplication. Pass `False` to keep the
SiLU result in FP32 until the product is rounded.

| Argument | Type | Shape and storage |
| --- | --- | --- |
| x | E4M3FN | Contiguous `[M, 4096]` |
| w | E4M3FN | Contiguous `[2*N, 4096]`, local gate rows followed by local up rows |
| sx | FP32 | `[M, 32]`, one scale per 128 channels, stride `(1, pitch)` with `pitch >= M` divisible by four |
| sw | FP32 | Contiguous `[2*N/128, 32]`, one scale per 128x128 block in weight order |
| out | BF16 | Contiguous `[M, N]`, separate from the inputs |

Use 16-byte aligned tensors on the same SM90 GPU. M must be positive and the
byte pitch of sx must fit in a signed 32-bit integer. N is the
intermediate width on this TP rank, a multiple of 128 up to 12288. For TP4 with
global width 12288, each rank stacks its own 3072 rows of gate and 3072 rows of up.
The operator does no routing or communication.

```python
import torch
import deep_gemm

# x, w, sw are already quantized as above. Convert row-major scales for TMA.
sx = deep_gemm.get_mn_major_tma_aligned_tensor(row_major_sx)
out = torch.empty((x.size(0), w.size(0) // 2), device=x.device, dtype=torch.bfloat16)
deep_gemm.sm90_fp8_gate_up(out, x, w, sx, sw)
```

Warm up each rounding mode before CUDA Graph capture. DeepJIT specializes the
rounding mode and takes M and N at launch. Run `python tests/test_sm90_fp8_gate_up.py`
on Hopper after building this fork from source with `DG_FORCE_BUILD=1`.

## Source

Ported from [tangpanyu/vllm at efb3a012](https://github.com/tangpanyu/vllm/tree/efb3a012ec133925df3a348e07636f8ebd378d1f/csrc/quantization/w8a8/fp8)
under [Apache-2.0](LICENSE-vllm). The device implementation in `sm90_fp8_gate_up.cuh`
uses the DeepGEMM namespace. The original `sm90_fp8_gate_up.cu` launch and binding
were adapted to DeepGEMM's tensor map helpers, DeepJIT and `torch.ops.deep_gemm`.
