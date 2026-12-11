# CUDA-graph decoder body

`HALO_CUDA_GRAPH_BODY=1` replays the decoder body's training forward and backward from one CUDA graph (`halo/models/body_graph.py`). It pays where the host launches kernels slower than the GPU runs them: Inkling-2-Mini's LoRA step on 1,024-token rows launches about 14,000 kernels, and one H100 NVL runs it in 0.239 s graphed against 0.434 s eager, with the same loss at every step.

## When it captures

The body runs from Liger's fused cross-entropy forward ([Liger kernels](liger-kernels.md)), which offers it to the graph first. A call is captured once all of these hold, and replayed after that:

- **Training.** The model is in training mode with grad enabled.
- **Unchecked layers.** Every text decoder layer runs unchecked: a reentrant checkpoint keeps the parameters out of the captured backward. Under the [checkpointing plan](../training-methods/callbacks.md#gradientcheckpointingplancallback) the graph captures only at a row shape whose plan leaves every layer unchecked. A composite's vision blocks keep their own flags.
- **Plain rows.** No positions, padding or cache. The body reads its padding mask and positions on the host, which a capture refuses. An all-ones mask is dropped, as the body would drop it, and the positions the body would build are held for the graph's life.
- **Repeated signature.** The call's tensor shapes, dtypes and constants must match the previous unchecked call's (`BODY_GRAPH_WARM_CALLS`, one). That eager call compiles what the checkpointed calls never ran.

One capture is made per body. A call with another signature, a checkpointed layer, positions or padding runs eagerly. The head and its loss always run eagerly, since the fused cross-entropy reads its token count on the host.

## Gradients and memory

A replay writes each parameter's gradient to a buffer the next replay overwrites, and autograd adopts an incoming gradient as `.grad` when the parameter has none. A hook on each trained parameter copies the first gradient of a step, so gradient accumulation adds each micro-batch to its own buffer.

The graph's private pool holds the step's activations: 14.5 GiB more reserved on the Mini row at 1,024 tokens. A capture that runs out of memory logs a warning, and the body runs eagerly for the rest of the run.

## Limits

- **One process.** A run of several ranks raises at its first training forward: a replay skips the Python of FSDP2's hooks and of every collective.
- **Tests.** `tests/gpu/models/test_body_graph.py` runs a tiny Inkling 2 and Inkling-2-Mini with their [compiled glue](../models/inkling2.md#compiled-glue): the replayed hidden state and gradients match the eager body's bit for bit, on one micro-batch and over three, and the refused calls and an out-of-memory capture run eagerly.
