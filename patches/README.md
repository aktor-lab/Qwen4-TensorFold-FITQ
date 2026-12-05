# TensorFold Engine Pointers

Engine modifications live in the public fork rather than inside this recipes repo:

- **Fork repository:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold)
- **Active branch:** `qwen4-fitq`, pinned at `76055ac6e318e0d630b9c8f12d1f575691ea5372` ([`ENGINE_PIN.json`](../ENGINE_PIN.json))
- **Base upstream commit:** `ashhart/TensorFold` @ `420bd93fbec9b019e5c3b3f3b317e9169892e963` (`1.3.7`)
- **Morrowmake FITQ patch series (`0001`–`0010`):** [`Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold`](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold) @ `c92e82da43702c7cf35d626323fe0342b22f79fc` (Apache-2.0)

Build note (`sm_120` / `sm_121`): use the README build line, `zig build native -Doptimize=safe -Dnvcc=<CUDA 13 nvcc> -Dsm=120` (or `-Dsm=121`) `-p out`, where `-Dnvcc` is the nvcc of a CUDA 13 install (check it with `<path>/nvcc --version`). `-Dtp-nvcc` only builds the tensor-parallel (`--tp`) mailbox kernel, which these single-GPU recipes do not use, so the README omits it.
Pin released engine tag/commit SHAs and binary SHA-256 checksums here when publishing a recipe version.
