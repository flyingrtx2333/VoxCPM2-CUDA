"""Isolated CUDA microbenchmark for the packed LocDiT gate/up activation."""

import json
import statistics

import torch

SOURCE = r"""
__device__ __forceinline__ unsigned short bf(float x) {
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ float fp(unsigned short x) {
    return __uint_as_float((unsigned int)x << 16);
}

extern "C" __global__ void activate(const unsigned short *input, unsigned short *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int base = (i / 4096) * 8192 + (i % 4096);
    float gate = fp(input[base]);
    float up = fp(input[base + 4096]);
    float silu = gate / (1.0f + expf(-gate));
    out[i] = bf(fp(bf(silu)) * up);
}
"""


def bench(batch, kernel):
    x = torch.randn((batch * 22, 8192), device="cuda", dtype=torch.bfloat16)
    g, u = x.chunk(2, dim=-1)
    output = torch.empty(g.shape, device=x.device, dtype=x.dtype)

    def eager():
        return torch.nn.functional.silu(g) * u

    def fused():
        kernel(grid=(output.numel() // 256, 1, 1), block=(256, 1, 1), args=[x, output])
        return output

    repeats = 132
    graphs = []
    for fn in (eager, fused):
        for _ in range(16):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                result = fn()
        graph.replay()
        graphs.append((graph, result))

    errors = (graphs[0][1] != graphs[1][1]).sum().item()
    times = [[], []]
    for i in range(16):
        for j in (i % 2, 1 - i % 2):
            graph = graphs[j][0]
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(12):
                graph.replay()
            end.record()
            end.synchronize()
            times[j].append(1000 * start.elapsed_time(end) / (12 * repeats))

    print(
        json.dumps(
            {
                "batch": batch,
                "errors": errors,
                "values": output.numel(),
                "median_us": [statistics.median(t) for t in times],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(1729)
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("Native BF16 support required")
    kernel = torch.cuda._compile_kernel(SOURCE, "activate")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for batch in (1, 2, 4):
            bench(batch, kernel)
