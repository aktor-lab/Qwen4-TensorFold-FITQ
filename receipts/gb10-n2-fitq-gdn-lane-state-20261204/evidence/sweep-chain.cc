#include <cuda.h>
#include <array>
#include <cstdio>
#include <cstdlib>

struct Lane {
    CUdeviceptr proj, conv, state, state_out, log, ctl, keep_proj, keep_hist;
    int row0, rows;
};
struct Lanes {
    Lane lane[16];
    int count;
};
static_assert(sizeof(Lane) == 72 && sizeof(Lanes) == 1160);

static void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "CUDA driver call failed: %s\n", message);
    std::exit(1);
}

static CUdeviceptr alloc_float(std::size_t n, unsigned bits) {
    CUdeviceptr memory;
    check(cuMemAlloc(&memory, n * sizeof(float)));
    check(cuMemsetD32(memory, bits, n));
    return memory;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const bool mixed = std::atoi(argv[2]) != 0;
    CUdevice dev;
    CUcontext context;
    CUmodule module;
    CUfunction chain;
    check(cuInit(0));
    check(cuDeviceGet(&dev, 0));
    check(cuDevicePrimaryCtxRetain(&context, dev));
    check(cuCtxSetCurrent(context));
    check(cuModuleLoad(&module, argv[1]));
    check(cuModuleGetFunction(&chain, module, "fn_gdn_lanes_chain"));

    constexpr int dk = 128, dv = 128, nk = 16, nv = 32, count = 8, max_rows = 32;
    constexpr unsigned quarter = 0x3e800000, small = 0x3b800000;
    CUdeviceptr q = alloc_float(max_rows * nk * dk, small);
    CUdeviceptr k = alloc_float(max_rows * nk * dk, small);
    CUdeviceptr v = alloc_float(max_rows * nv * dv, quarter);
    CUdeviceptr gates = alloc_float(max_rows * nv * 2, quarter);
    CUdeviceptr y = alloc_float(max_rows * nv * dv, 0);
    int log_rows = 128, store_above = 0;

    // Distinct layer states avoid recycling the 16 MiB working set across launches.
    std::array<Lanes, 8> layers{};
    for (auto& layer : layers) {
        int row0 = 0;
        for (int i = 0; i < count; ++i) {
            const int rows = mixed ? 1 + i % 4 : 1;
            layer.lane[i].state = alloc_float(nv * dv * dk, quarter + (i << 17));
            layer.lane[i].row0 = row0;
            layer.lane[i].rows = rows;
            row0 += rows;
        }
        layer.count = count;
    }
    auto batch = [&]() {
        for (auto& layer : layers) {
            void* args[] = {&q, &k, &v, &gates, &y, &log_rows, &store_above, &layer};
            check(cuLaunchKernel(chain, nv, dv / 16, count, 128, 1, 1, 0, nullptr, args, nullptr));
        }
    };
    for (int warm = 0; warm < 20; ++warm) batch();
    CUevent start, done;
    check(cuEventCreate(&start, CU_EVENT_DEFAULT));
    check(cuEventCreate(&done, CU_EVENT_DEFAULT));
    for (int sample = 0; sample < 12; ++sample) {
        check(cuEventRecord(start, nullptr));
        for (int rep = 0; rep < 25; ++rep) batch();
        check(cuEventRecord(done, nullptr));
        check(cuEventSynchronize(done));
        float ms = 0;
        check(cuEventElapsedTime(&ms, start, done));
        std::printf("sample %d %.5f\n", sample, ms * 1000 / (25 * layers.size()));
    }
    // Digest every state byte and output byte after the same operations on every arm.
    unsigned long long hash = 14695981039346656037ull;
    const auto digest = [&](CUdeviceptr device, std::size_t n) {
        auto* host = static_cast<unsigned char*>(std::malloc(n));
        if (!host) std::exit(2);
        check(cuMemcpyDtoH(host, device, n));
        for (std::size_t i = 0; i < n; ++i) {
            hash ^= host[i];
            hash *= 1099511628211ull;
        }
        std::free(host);
    };
    for (const auto& layer : layers)
        for (int i = 0; i < count; ++i)
            digest(layer.lane[i].state, nv * dv * dk * sizeof(float));
    digest(y, max_rows * nv * dv * sizeof(float));
    std::printf("output-and-state-digest %016llx\n", hash);
    for (auto& layer : layers) {
        for (int i = 0; i < count; ++i) {
            check(cuMemFree(layer.lane[i].state));
            if (mixed) check(cuMemFree(layer.lane[i].state_out));
        }
    }
    for (auto memory : {q, k, v, gates, y}) check(cuMemFree(memory));
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(dev));
}
