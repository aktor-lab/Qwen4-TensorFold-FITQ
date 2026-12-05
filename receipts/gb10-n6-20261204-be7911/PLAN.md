# Internal run | Qwen4 MoE GDN dispatch on DGX Spark #6

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

Controlled A/B on DGX Spark #6 lease 3. Parent e8d655b38 versus 7ac5f40e with key-head scan disabled, same r4096 4.00 bpw weights, native CUDA, greedy, thinking and prompt cache off. Internal run isolated key-head scan drift from the decode-side dispatch. Six chat prompts at 128 generated token IDs, solo and concurrent, in plain and DFlash2, gate performance. Then four independent server loads per mode in ABBA order, six samples per cell and arm, exact 8,192 input and 128 output at c=1 and c=8, and exact 32,768 input with one output token at c=1. Allow about 20–35 minutes including loads. Use the higher control median, bootstrap matched samples, protect c=8 and require a clean speedup. Track the 5% milestone separately. No additional GPU is used.
