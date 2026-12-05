# Launcher & Verification Tools

Collaborators: Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.

This directory holds clean user-facing runtime tools once a release is ready:

- `start.sh` — GPU/VRAM detection, SHA-256 verified binary & weight fetch, and OpenAI-compatible server launch
- Checksum manifests for pinned TensorFold binaries (`sm_120` `x86_64` and `sm_121` `aarch64`)

## `fitq_rot_in_cap.py` — make a FITQ 1.0 file loadable by TensorFold (`rot_in <= 4096`)

FITQ 1.0 (FORMAT.md §7.2) requires engines to support input Hadamard blocks up to 4,096 and lets them refuse larger
ones, while the converter's default picks the largest power of two dividing K. Every Qwen4-35B-A3B hyper-connection
read-out (`*.input_mix_weight_down.weight`, K = 4 × 2048 = 8192) therefore carries `rot_in` 8192 and TensorFold
refuses the file. For new conversions pass `--rot-in-max 4096`. For an existing file this tool re-encodes only the
records above the cap, from the original BF16 weights with each record's own sign vectors (`plain8` stays `plain8`;
trellis `packed` records become `plain8`), copies every other payload byte, and recomputes `tensor_sha256`,
`weights_sha256` and the header signature with the fitq package's own writer helpers.

```sh
python tools/fitq_rot_in_cap.py --src OLD/model.fitq --orig /path/to/Qwen4-35B-A3B --dst NEW/model.fitq \
    --report NEW/rot_in_cap.json --copy-folder [--fitq-src /path/to/morrowmake/fitq]
fitq verify NEW                                   # must PASS
tf-fitq-admit NEW/model.fitq --card-cap 100        # must be ADMITTED, 0 refused
```

Needs one CUDA GPU (Hadamard rotations in FP64), about 3 GB host RAM and about 1 min for a 40 GB file on NVMe; the
output is deterministic (a rerun reproduced the 4.00 bpw result byte for byte). With nothing above the cap it writes
a report and exits without creating a file. On the 4.00 bpw checkpoint it re-encoded 83 records and lowered their
mean relative weight error from 1.19 % to 0.95 %; held-out KL against BF16 is unchanged (see
`receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md`).
