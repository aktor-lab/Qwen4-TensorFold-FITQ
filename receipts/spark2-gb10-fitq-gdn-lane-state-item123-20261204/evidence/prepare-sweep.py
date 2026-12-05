from pathlib import Path
from sys import argv
src = Path(argv[1]).resolve()
root = Path.cwd()
for variant in ('head-tile', 'lane-first'):
    out = root / variant
    out.mkdir(exist_ok=True)
    rows = (src / 'flashnext_gdn_rows8.cuh').read_text()
    old = """float* __restrict__ ys_out) {
    const int hv = blockIdx.x, hk = hv / (NV / NK), row = blockIdx.y * 16 + threadIdx.x / T, t = threadIdx.x % T;"""
    new = """float* __restrict__ ys_out,
                                      int hv = blockIdx.x, int tile = blockIdx.y) {
    const int hk = hv / (NV / NK), row = tile * 16 + threadIdx.x / T, t = threadIdx.x % T;"""
    assert old in rows
    (out / 'flashnext_gdn_rows8.cuh').write_text(rows.replace(old, new))
    batch = (src / 'flashnext_batch.cu').read_text()
    begin = batch.index('static __device__ __forceinline__ void gdn_rows(')
    end = batch.index('extern "C" __global__', begin)
    wrapper = batch[begin:end].replace('float* __restrict__ ys_out) {',
        'float* __restrict__ ys_out, int hv = blockIdx.x, int tile = blockIdx.y) {')
    batch = batch[:begin] + wrapper.replace('rows, ys_out);', 'rows, ys_out, hv, tile);') + batch[end:]
    begin = batch.index('static __device__ __forceinline__ void gdn_rows_late(')
    end = batch.index('extern "C" __global__', begin)
    wrapper = batch[begin:end].replace('float* __restrict__ ys_out) {',
        'float* __restrict__ ys_out, int hv = blockIdx.x, int tile = blockIdx.y) {')
    batch = batch[:begin] + wrapper.replace('rows, ys_out);', 'rows, ys_out, hv, tile);') + batch[end:]
    (out / 'flashnext_batch.cu').write_text(batch)
    lanes = (src / 'flashnext_gdn_lanes.cuh').read_text()
    begin = lanes.index('static __device__ __forceinline__ void gdn_lanes_chain(')
    end = lanes.index('// Every lane', begin)
    chain = lanes[begin:end]
    old = '    if (static_cast<int>(blockIdx.z) >= t.n) return;\n    const fn_lanes::Lane& l = t.l[blockIdx.z];'
    swizzles = {
        'head-tile': 'hv = blockIdx.y * 4 + blockIdx.x / 8;\n            tile = blockIdx.x % 8;',
        'lane-first': 'hv = blockIdx.y * 4 + blockIdx.x / 8;\n            tile = blockIdx.z;\n            lane = blockIdx.x % 8;',
    }
    new = f"""    int hv = blockIdx.x, tile = blockIdx.y, lane = blockIdx.z;
    if constexpr (NK == 16 && NV == 32) {{
        if (gridDim.z == 8) {{
            {swizzles[variant]}
        }}
    }}
    if (lane >= t.n) return;
    const fn_lanes::Lane& l = t.l[lane];"""
    assert old in chain
    chain = chain.replace(old, new).replace('ys + r0 * (NV * DV));', 'ys + r0 * (NV * DV), hv, tile);')
    chain = chain.replace('ys + (size_t)l.row0 * NV * DV);', 'ys + (size_t)l.row0 * NV * DV, hv, tile);')
    (out / 'flashnext_gdn_lanes.cuh').write_text(lanes[:begin] + chain + lanes[end:])
