# TensorFold GDN dispatch on DGX Spark #6

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)

Controlled A/B on DGX Spark #6 (GB10), pinned engine parent e8d655b3858df49e6c7b95984b8ced2f38b207be, internal run r4096 4.00 bpw pack, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). Hold the model, drafter, context, prompt cache (disabled), greedy sampler, request panel, and serving flags fixed per mode. Gate on static resources and host checks, then FITQ contract and exact 32-token parity, then exact six-prompt 128-token parity and 8K c=1/c=8 decode plus 32K prefill in cold ABBA for plain and DFlash2. Stop before throughput if parity fails. Target no protected cell regression over 2%, and a confirmed gain over the faster control. Use three prompts with repeated samples as supported by the internal run harness. Budget 20–40 minutes for first clean build, 5–10 minutes for contract and short parity, and 30–60 minutes for a qualified bracket, including cold loads.
