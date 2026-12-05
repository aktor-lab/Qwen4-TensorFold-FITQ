# Claim under test

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

Internal run found that turning off the Qwen4 MoE chunked key-head scan in 7ac5f40e restored exact 32-token parity against e8d655b38 for six chat prompts and nine long requests per mode. It left the decode-side dispatch changes and TPR path in place. Its receipt contains native build and CUDA contract evidence. Internal run uses the same pinned binaries, verified by hash, and checks whether those decode-side changes yield higher serving throughput on DGX Spark #6. The earlier run's r4096 4.00 bpw FITQ pack and local RadixArk DFlash2 are held fixed. This is a fixed-runtime comparison with greedy sampling, no thinking, and prompt cache disabled.
