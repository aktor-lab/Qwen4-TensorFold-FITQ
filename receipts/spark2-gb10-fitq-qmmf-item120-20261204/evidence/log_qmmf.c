#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <stdio.h>
#include <string.h>

typedef CUresult (*Launch)(CUfunction, unsigned, unsigned, unsigned,
                          unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **);
typedef CUresult (*LaunchEx)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef CUresult (*FuncName)(const char **, CUfunction);
static Launch launch;
static LaunchEx launch_ex;
static FuncName func_name;

static void record(CUfunction fn, unsigned gx, unsigned gy, unsigned gz, void **args) {
    const char *name = NULL;
    if (!args || !func_name || func_name(&name, fn) != CUDA_SUCCESS || !name ||
        !(strstr(name, "tf_qmmf11qmmf_kernel") || strstr(name, "tf_qmmf_bf16_narrow"))) return;
    unsigned shape = 6;
    if (strstr(name, "narrow8")) shape = 5;
    if (strstr(name, "narrow48")) shape = 4;
    void *stack[18];
    int frames = backtrace(stack, 18);
    flockfile(stderr);
    fprintf(stderr, "QMMF %s %u %u %u %d %d %d %d", name, gx, gy, gz,
            *(int *)args[shape], *(int *)args[shape+1], *(int *)args[shape+2], *(int *)args[shape+3]);
    for (int i = 1; i < frames; ++i) fprintf(stderr, " %p", stack[i]);
    fputc('\n', stderr);
    funlockfile(stderr);
}

static CUresult log_launch(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                           unsigned bx, unsigned by, unsigned bz, unsigned shared,
                           CUstream stream, void **args, void **extra) {
    record(fn, gx, gy, gz, args);
    return launch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
}

static CUresult log_launch_ex(const CUlaunchConfig *cfg, CUfunction fn, void **args, void **extra) {
    record(fn, cfg->gridDimX, cfg->gridDimY, cfg->gridDimZ, args);
    return launch_ex(cfg, fn, args, extra);
}

void *dlsym(void *handle, const char *symbol) {
    void *(*resolve)(void *, const char *) = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    void *real = resolve(handle, symbol);
    if (!real) return real;
    if (strcmp(symbol, "cuLaunchKernel") == 0) {
        launch = (Launch)real;
        func_name = (FuncName)resolve(handle, "cuFuncGetName");
        return log_launch;
    }
    if (strcmp(symbol, "cuLaunchKernelEx") == 0) {
        launch_ex = (LaunchEx)real;
        return log_launch_ex;
    }
    return real;
}
