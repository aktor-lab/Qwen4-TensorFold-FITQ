# Qwen4-TensorFold-FITQ — Instructions for Coding Agents

These steps are for an agent (or a person) who wants to set up, run and verify the
Qwen4-35B-A3B FITQ recipes (TensorFold engine) from this repository.
`README.md` has the full commands and per-card numbers; this file is the short checklist.

Recipes by **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

## 1. Check the machine first

- Find the GPU with `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`.
- Pick the FITQ size from the weights table in `README.md` (6.00, 5.00, 4.00 or 3.50 bpw) so it fits
  your card, and plan for the FITQ-6 DFlash2 drafter as well.
- Check free disk for the chosen size plus the drafter. Stop and ask the user if there is not enough.

## 2. Build the pinned engine

- `ENGINE_PIN.json` is the source of truth for the TensorFold branch and the exact 40-character commit.
- Clone that branch, check out the pinned commit, and confirm `git rev-parse HEAD` matches it. Stop if it does not.
- Build TensorFold as `README.md` describes for your GPU architecture.

## 3. Get the weights

- Download the FITQ size you picked and the DFlash2 drafter from the links in `README.md`.
- Check every file against the SHA-256 listed in `README.md` or the model card in `hf-model-cards/`.

## 4. Run

- Start the server with the command for your card in `README.md`.
- Smoke test: `curl -s http://127.0.0.1:8080/v1/models`, then one short `/v1/chat/completions` request.

## 5. Verify

- Run `aktor-verify` against the running server. Pass the engine commit from `ENGINE_PIN.json`
  as `--engine-version` and the GPU index with `--gpu`. Keep the receipt directory it writes.
- Check the receipt with `aktor-verify --check <receipt-dir>`. It must exit 0 with every sanity check passing.
- Compare your tok/s with `RESULTS.md` and the receipts under `receipts/`. Measure at stock clocks
  and do not run with profiling flags on timed runs.

## 6. Report

- Report the GPU, FITQ size, engine commit, the `aktor-verify` result and your numbers.
- Do not publish numbers that did not pass verification.
