# Internal run Cell 2 · FITQ 6.00 strict 400-ID panel, RTX PRO 6000 Blackwell (96 GB)

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai) are equal collaborators.

**PASS.** 234/234 streams (93,600 IDs) match the cold plain A1 arm exactly; 0 splits (B1 0, B2 0, A2 0). Memguard triggers 0 in all four servers. Private receipt; nothing public.

- Host RTX PRO 6000 box, NVIDIA RTX PRO 6000 Blackwell Workstation Edition (sm_120, 600 W), driver 580.196.07, `--context 16384 --parallel 8` (same as Cell 5a/5b). A T400 4 GB is also installed and unused.
- Harness: Internal run/Cell 5a/5b harness unchanged except model name `qwen4-fitq-6p00` (`cell2.sh`, `gates.py`, `abba.py`, `guarded.sh`). A = plain, B = DFlash2 (drafter 47406efe). Cold A1 → B1 → B2 → A2, 78 streams per arm (c=1 6, c=4 24, c=8 48), `--max-tokens 400`.
- TensorFold source 0892d1ae13a19aee11027afffa2ae30029421f54. Binary: portable build `-Doptimize=safe -Dcpu=x86_64_v3 -Dsm=120`, sha256 6cc2ab117f9b5bd3433e08a47834f69cbc399177439c3f7387ba6e83149096c0, 182,404,136 B.
- Pack `model.fitq` sha256 7f11e5a3af95a1c2c2de1c0e350dd1f471f0d9ed28ef0325f27245d9a6e80c01, 48,431,239,424 B. Drafter `drafter.fitq` sha256 47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2, 455,691,840 B. Other digests in `load-digests.txt`.
- Launch history: the first launch died after 91 s before serving because the engine refused the pack (LICENSE and three other metadata files were missing beside `model.fitq`); they were copied from the Cell 3 model directory and the panel was relaunched. The failed attempt produced no result.
- Clock state (gpu_run.py `clock_state`, verbatim): `{'lock_units': [], 'sparkdash_cap': None, 'power_limit_w': 600.0, 'power_default_w': 600.0, 'max_sm_mhz': 3090, 'stock': True}`. See `clock-state.txt`, `run-environment.txt`, `abba-*.clocks`.

Pooled median aggregate decode tok/s:

| Concurrency | Plain | DFlash2 | DF2/plain |
|---:|---:|---:|---:|
| 1 | 170.26 | 230.79 | 1.351 |
| 4 | 345.23 | 365.68 | 1.059 |
| 8 | 422.44 | 407.06 | 0.963 |

Full per-workload numbers, paired bootstrap and server wall/RAM stats: `abba-summary.json`.

Local paths and host names were replaced with placeholders.
`abba.py` was sanitized after the run; sha256 of the original file: `7d3015cf4eae70e53c8ae0fc0811c761ac890cd416bec677b7983ed3b82867c4`.
`cell2.sh` was sanitized after the run; sha256 of the original file: `78885431e4839cc4c17e0013fb5f72c31f8778195d0b0f3c6768d487abbc81a1`.
`gates.py` was sanitized after the run; sha256 of the original file: `562aa372cff09cab7bcc3fe91d0e07bafcc9a379cc373a58745998f1da7a4914`.
`guarded.sh` was sanitized after the run; sha256 of the original file: `ebfe78e426a2ecd5b224d4b69770fdf473680bb26c8c3c09cabf11afe5ab8044`.
`prompts.py` was sanitized after the run; sha256 of the original file: `264f438a101a41e08333dc282e934c8eb1ff9a0650d97c9539d1ed194150760f`.
