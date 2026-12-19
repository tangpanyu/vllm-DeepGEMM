// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from tangpanyu/vllm@efb3a012 to use DeepGEMM tensor maps and DeepJIT.

#pragma once

#include <algorithm>
#include <format>

#include "../../runtime/runtime.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

static void launch_sm90_fp8_gate_up(const torch::stable::Tensor& out,
                                    const torch::stable::Tensor& x,
                                    const torch::stable::Tensor& w,
                                    const torch::stable::Tensor& sx,
                                    const torch::stable::Tensor& sw,
                                    int m, int n, bool round_silu) {
    // Only the SiLU rounding mode is specialized. Token counts and local TP
    // widths are launch arguments so the same binary handles ragged batches.
    const auto kernel = jit->compile("sm90_fp8_gate_up", std::format(R"(
#include <deep_gemm/impls/sm90_fp8_gate_up.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::sm90_gate_up::gate_up_kernel<{}>);
}}
)", round_silu));

    const auto tx = make_tma_2d_desc(x, 4096, m, 128, 128, 4096, 128);
    const auto tw = make_tma_2d_desc(w, 4096, 2 * n, 128, 128, 4096, 128);
    // M is the contiguous axis of the activation scales. Only the pitch is padded.
    const auto ts = make_tma_2d_desc(sx, m, 32, 128, 1, static_cast<int>(sx.stride(1)), 0);
    const auto th = make_tma_2d_desc(out, n, m, 64, 64, n, 128);
    const int tasks = ceil_div(m, 128) * (n / 128);
    jit->launch(kernel, {
        .num_smem_bytes = SM90ArchSpec::smem_capacity,
        .grid_dim = dim3(std::min(tasks, runtime->get_num_sms())),
        .block_dim = dim3(384),
    }, m, n, sw.const_data_ptr<float>(), tx, tw, ts, th);
}

} // namespace deep_gemm
