"""FlashAttention 4's SM90 forward kernel in the CuTe DSL and the modules it imports, from the flash-attn-4 4.0.0b37
wheel (github.com/Dao-AILab/flash-attention, BSD-3-Clause: LICENSE and AUTHORS here), with its ``flash_attn.cute``
imports renamed to this package. Not ``flash_attn.cute`` itself: Halo reads that name as FA4 installed. Halo adds
``relative_band.py`` and changes ``flash_fwd_sm90.py`` and ``mask.py`` so the forward reads Inkling 2's relative-logit
band, a first key per query and a sink per query row; the other modules are as released."""
