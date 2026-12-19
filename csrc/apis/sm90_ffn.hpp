// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from tangpanyu/vllm@efb3a012 for the deep_gemm operator namespace.

#pragma once

#include <limits>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>

#include "../jit_kernels/impls/sm90_fp8_gate_up.hpp"

namespace deep_gemm {

static void sm90_fp8_gate_up(const torch::stable::Tensor& out,
                             const torch::stable::Tensor& x,
                             const torch::stable::Tensor& w,
                             const torch::stable::Tensor& sx,
                             const torch::stable::Tensor& sw,
                             bool round_silu) {
    using torch::headeronly::ScalarType;
    for (const auto* t : {&out, &x, &w, &sx, &sw}) {
        DG_HOST_ASSERT(t->is_cuda() and t->device() == x.device() and t->dim() == 2);
        DG_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(t->const_data_ptr()) % 16 == 0);
    }
    DG_HOST_ASSERT(x.scalar_type() == ScalarType::Float8_e4m3fn and w.scalar_type() == x.scalar_type());
    DG_HOST_ASSERT(sx.scalar_type() == ScalarType::Float and sw.scalar_type() == ScalarType::Float);
    DG_HOST_ASSERT(out.scalar_type() == ScalarType::BFloat16);

    const auto m = x.size(0), n = out.size(1);
    DG_HOST_ASSERT(m > 0 and m <= std::numeric_limits<int>::max() - 127 and x.size(1) == 4096);
    DG_HOST_ASSERT(n > 0 and n <= 12288 and n % 128 == 0 and out.size(0) == m);
    DG_HOST_ASSERT(w.size(0) == 2 * n and w.size(1) == 4096);
    DG_HOST_ASSERT(sx.size(0) == m and sx.size(1) == 32);
    DG_HOST_ASSERT(sw.size(0) == 2 * n / 128 and sw.size(1) == 32);
    DG_HOST_ASSERT(x.is_contiguous() and w.is_contiguous() and sw.is_contiguous() and out.is_contiguous());
    DG_HOST_ASSERT(sx.stride(0) == 1 and sx.stride(1) >= m and sx.stride(1) % 4 == 0);
    // make_tma_2d_desc multiplies the pitch by the element size in a signed int.
    constexpr int max_sx_pitch = std::numeric_limits<int>::max() / sizeof(float);
    DG_HOST_ASSERT(sx.stride(1) <= max_sx_pitch);

    const torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
    DG_HOST_ASSERT(jit->device.get_arch_major() == 9 and jit->device.get_arch_minor() == 0);
    launch_sm90_fp8_gate_up(out, x, w, sx, sw, static_cast<int>(m), static_cast<int>(n), round_silu);
}

} // namespace deep_gemm

STABLE_TORCH_LIBRARY_FRAGMENT(deep_gemm, m) {
    m.def("sm90_fp8_gate_up(Tensor(a!) out, Tensor x, Tensor w, Tensor sx, Tensor sw, bool round_silu) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(deep_gemm, CUDA, m) {
    m.impl("sm90_fp8_gate_up", TORCH_BOX(&deep_gemm::sm90_fp8_gate_up));
}
