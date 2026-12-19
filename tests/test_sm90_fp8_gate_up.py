import unittest

import torch
import torch.nn.functional as F

import deep_gemm as dg


def make_inputs(m, n):
    # Small integers and binary fractions keep the block dot products exact.
    def fp8(rows):
        return torch.randint(-4, 5, (rows, 4096), device='cuda', dtype=torch.float32).to(torch.float8_e4m3fn)

    def scales(rows):
        return torch.randint(2, 9, (rows, 32), device='cuda', dtype=torch.float32) / 32

    return fp8(m), fp8(2 * n), dg.get_mn_major_tma_aligned_tensor(scales(m)), scales(2 * n // 128)


def reference(x, w, sx, sw, round_silu):
    # Dequantize the inputs independently, then run one ordinary FP32 matmul.
    x = x.float().view(-1, 32, 128) * sx.unsqueeze(-1)
    w = w.float().view(-1, 128, 32, 128) * sw[:, None, :, None]
    gate, up = (x.view(-1, 4096) @ w.view(-1, 4096).T).bfloat16().chunk(2, dim=1)
    gate = F.silu(gate.clamp(max=10).float())
    if round_silu:
        gate = gate.bfloat16()
    return (gate * up.clamp(-10, 10)).bfloat16()


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), 'Requires SM90')
class TestSM90FP8GateUp(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_reference(self):
        # The last case exercises a TP4 shard, padded scale pitch and repeated CTA tasks.
        for m, n in [(1, 128), (129, 256), (2049, 3072)]:
            inputs = make_inputs(m, n)
            storage = torch.full((m + 1, n), -1024, dtype=torch.bfloat16, device='cuda')
            out = storage[:m]
            for mode in (True, False):
                with self.subTest(m=m, n=n, round_silu=mode):
                    out.fill_(float('nan'))
                    dg.sm90_fp8_gate_up(out, *inputs, round_silu=mode)
                    expected = reference(*inputs, round_silu=mode)
                    # The device uses approximate exp2 and division in SiLU.
                    torch.testing.assert_close(out, expected, rtol=0.016, atol=1e-7)
                    # A relative tolerance alone would also accept the wrong rounding mode.
                    self.assertGreater((out == expected).float().mean().item(), 0.999)
                    self.assertTrue((storage[m] == -1024).all().item())

    def test_graph_replay(self):
        inputs = make_inputs(129, 3072)
        out = torch.empty((129, 3072), dtype=torch.bfloat16, device='cuda')
        dg.sm90_fp8_gate_up(out, *inputs)
        before = out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dg.sm90_fp8_gate_up(out, *inputs)
        for dst, src in zip(inputs, make_inputs(129, 3072)):
            dst.copy_(src)
        expected = torch.empty_like(out)
        dg.sm90_fp8_gate_up(expected, *inputs, round_silu=True)
        graph.replay()
        self.assertFalse(torch.equal(before, expected))
        self.assertTrue(torch.equal(out, expected))

    def test_invalid_inputs(self):
        x, w, sx, sw = make_inputs(7, 128)
        out = torch.empty((7, 128), dtype=torch.bfloat16, device='cuda')
        with self.assertRaises(RuntimeError):
            dg.sm90_fp8_gate_up(out, x, w, sx.contiguous(), sw)
        with self.assertRaises(RuntimeError):
            dg.sm90_fp8_gate_up(out, x, w, sx.T.contiguous().T, sw)  # pitch 7
        with self.assertRaises(RuntimeError):
            dg.sm90_fp8_gate_up(out, x, w[:128], sx, sw)
        with self.assertRaises(RuntimeError):
            dg.sm90_fp8_gate_up(out.float(), x, w, sx, sw)


if __name__ == '__main__':
    unittest.main()
