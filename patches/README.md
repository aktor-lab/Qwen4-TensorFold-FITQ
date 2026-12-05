# TensorFold Engine Pointers

Engine modifications live in the public fork rather than inside this recipes repo:

- **Fork repository:** [`Maxrio9/TensorFold`](https://github.com/Maxrio9/TensorFold)
- **Active branch:** `qwen4-fitq`
- **Base upstream commit:** `ashhart/TensorFold` @ `420bd93fbec9b019e5c3b3f3b317e9169892e963` (`1.3.7`)
- **Morrowmake FITQ patch series (`0001`–`0010`):** [`Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold`](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold) @ `c92e82da43702c7cf35d626323fe0342b22f79fc` (Apache-2.0)

Build note (`sm_120` / `sm_121`): pass `-Dsm=120` (or `-Dsm=121`) with `-Dnvcc=... -Dtp-nvcc=...` directly rather than `-Dgpu=...`.
Pin released engine tag/commit SHAs and binary SHA-256 checksums here when publishing a recipe version.
