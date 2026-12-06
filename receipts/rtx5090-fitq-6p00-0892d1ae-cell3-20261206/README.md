# Internal run Cell 3 · FITQ 6.00 strict 400-ID panel, RTX 5090, 147,456-token window

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai) are equal collaborators.

**PASS.** 234/234 streams (93,600 IDs) match the cold plain A1 arm exactly; 0 splits (B1 0, B2 0, A2 0). Memguard triggers 0 in all four servers. Private receipt; nothing public.

- Host RTX 5090 box, NVIDIA GeForce RTX 5090 32 GB (sm_120), driver 610.43.02, `--context 147456 --parallel 1` (server: "1 stream at once, 2.15 GiB each at a 147456-token window", 27.39 GiB model). Streams at c=4/c=8 therefore queue behind one slot; the parity result is unaffected but the c=4/c=8 tok/s below are serialized, not concurrent-batched.
- Harness: Internal run/Cell 5a/5b harness unchanged except model name `qwen4-fitq-6p00` (`cell3.sh`, `gates.py`, `abba.py`, `guarded.sh`). A = plain, B = DFlash2 (drafter 47406efe). Cold A1 → B1 → B2 → A2, 78 streams per arm (c=1 6, c=4 24, c=8 48), `--max-tokens 400`.
- TensorFold source 0892d1ae13a19aee11027afffa2ae30029421f54. Binary: portable build `-Doptimize=safe -Dcpu=x86_64_v3 -Dsm=120`, sha256 6cc2ab117f9b5bd3433e08a47834f69cbc399177439c3f7387ba6e83149096c0, 182,404,136 B. The first launch used the native-CPU build (sha 144e507b...) built on RTX PRO 6000 box (Xeon w7-3465X); it died with an illegal instruction on this Ryzen 9 9950X before serving, so it produced no result.
- Pack `model.fitq` sha256 7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01, 48,431,239,424 B. Drafter `drafter.fitq` sha256 47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2, 455,691,840 B. Other digests in `load-digests.txt`.
- Clock state (gpu_run.py `clock_state`, verbatim): `{"lock_units": [{"name": "gpu-clock-2200.service", "enabled": "disabled", "active": "inactive", "engaged": false, "nvidia_smi": "nvidia-smi -lgc 300,2200"}, {"name": "nvidia-powerlimit.service", "enabled": "enabled", "active": "active", "engaged": true, "nvidia_smi": "nvidia-smi -pl 450"}], "sparkdash_cap": null, "power_limit_w": 450.0, "power_default_w": 600.0, "max_sm_mhz": 3105, "stock": false}`. Not stock: 450 W power limit engaged (default 600 W), no SM clock lock. See `clock-state.txt`, `run-environment.txt`, `abba-*.clocks`.

Median aggregate decode tok/s (median across the six workload medians):

| Concurrency | Plain | DFlash2 |
|---:|---:|---:|
| 1 | 182.18 | 248.83 |
| 4 | 152.23 | 201.37 |
| 8 | 147.95 | 193.0 |

Full per-workload numbers, paired bootstrap and server wall/RAM stats: `abba-summary.json`.

Local paths and host names were replaced with placeholders.
`abba.py` was sanitized after the run; sha256 of the original file: `7d3015cf4eae70e53c8ae0fc0811c761ac890cd416bec677b7983ed3b82867c4`.
`cell3.sh` was sanitized after the run; sha256 of the original file: `30ce3aa5e71c324cc030eaca09821b15596853e8253d3843a96c77debd316a4d`.
`gates.py` was sanitized after the run; sha256 of the original file: `562aa372cff09cab7bcc3fe91d0e07bafcc9a379cc373a58745998f1da7a4914`.
`guarded.sh` was sanitized after the run; sha256 of the original file: `ebfe78e426a2ecd5b224d4b69770fdf473680bb26c8c3c09cabf11afe5ab8044`.
`prompts.py` was sanitized after the run; sha256 of the original file: `264f438a101a41e08333dc282e934c8eb1ff9a0650d97c9539d1ed194150760f`.
