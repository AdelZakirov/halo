# Training chain of the submitted model

The submitted model is the last of fourteen stages, and a scale of its gate, that start from `thinkingmachines/Inkling-2-Mini` (Hub revision
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`). Every stage ran in the public image `halo:hopper-1.3.0` on H200 GPUs, with
`HALO_INKLING2_COMPILE=1`, and every stage after the first starts from its parent's adapters and memory layer:

```bash
python -m memory.replicas memory/recipes/<recipe>.yaml --output_dir=$OUT/<stage> \
    --init_adapters=$OUT/<parent> --init_memory=$OUT/<parent>/memory.pt [overrides]
```

`memory.replicas` runs one training process per GPU and averages them (`memory/replicas.py`). The data files are in
[pilgrim008/inkling-2-mini-session-memory-data](https://huggingface.co/datasets/pilgrim008/inkling-2-mini-session-memory-data)
under the paths the recipes read, `data/datasets/<folder>/<file>`. In the table, a commit is the one the stage ran on in
our private working history; the public branch holds the final code as one commit. Between `800ed08d` and `1cb91803`
only the evaluation code under `memory/` changed (`answer.py`, `score.py`, `overlap.py`); `1cb91803` added the
first-person data scripts and the two persona recipes, and no other training code.

| # | Stage | Recipe | Parent | Steps | Train data | GPUs | Wall time | Commit |
|---|---|---|---|---|---|---|---|---|
| 1 | mem-notes-k256-cards | `mini-memory-l3-notes-k256.yaml` | base model | 10 000 | `memory_people/train-notes-mix.jsonl` | 4 | 7 h 49 min | `bd5945c7` |
| 2 | mem-roll-cards (sampling) | `python -m memory.rollouts` | 1 | | `memory_long/train-retain.jsonl` | 7 × 1 | 53 min | `2349fca9` |
| 3 | mem-grpo-k256-cards | `mini-memory-l3-grpo-k256.yaml` | 1 | 1 400 | `memory_grpo/rollouts-cards-split.jsonl` | 2 | 1 h 20 min | `2349fca9` |
| 4 | mem-key-grpo3 | `mini-memory-l3-key.yaml` | 3 | 6 000 | `memory_key/train-key-mix.jsonl` | 4 | 4 h 55 min | `7e9f14f6` |
| 5 | mem-key-long2 | `mini-memory-l3-key-long-stage5.yaml` | 4 | 3 000 of 14 500 | `memory_key/train-key-mix.jsonl` | 4 | 2 h 44 min | `ea9f4eb4` |
| 6 | mem-key-long3 | `mini-memory-l3-key-long.yaml` | 5 (step 3 000) | 8 000 | `memory_key/train-key-mix-12k.jsonl` | 4 | 6 h 22 min | `b5fcd1a1` |
| 7 | mem-gate-key2 | `mini-memory-l3-gate-key.yaml` | 6 | 1 500 | `memory_key/train-key-mix-12k.jsonl` | 4 | 1 h 16 min | `5fa0d3e2` |
| 8 | mem-gate-grpo-text2 | `mini-memory-l3-gate-grpo-text.yaml` | 7 | 1 000 | `memory_key/train-key-gate-12k.jsonl` | 2 | 1 h 20 min | `5fa0d3e2` |
| 9 | mem-key-floor | `mini-memory-l3-key-sharp.yaml` | 8 | 2 000 | `memory_key/train-key-longmix.jsonl` | 4 | 2 h 29 min | `11494877` |
| 10 | mem-key-floor-long | `mini-memory-l3-key-sharp-long.yaml` | 9 | 6 000 | `memory_key/train-key-longmix.jsonl` | 4 | 6 h 54 min | `800ed08d` |
| 11 | mem-gate-key-floor-long | `mini-memory-l3-gate-key.yaml` + `--sharp_read=30 --sharp_read_floor=0.5` | 10 | 1 500 | `memory_key/train-key-mix-12k.jsonl` | 4 | 1 h 18 min | `800ed08d` |
| 12 | mem-gate-text-floor-long | `mini-memory-l3-gate-grpo-text.yaml` + `--sharp_read=30 --sharp_read_floor=0.5` | 11 | 1 000 | `memory_key/train-key-gate-12k.jsonl` | 2 | 1 h 25 min | `800ed08d` |
| 13 | mem-persona | `mini-memory-l3-persona.yaml` | 12 | 1 200 | `memory_persona/train-persona-mix.jsonl` | 4 | 1 h 9 min | `1cb91803` |
| 14 | mem-persona-gate | `mini-memory-l3-persona-gate.yaml` + `--sharp_read=30 --sharp_read_floor=0.5` | 13 | 600 | `memory_persona/train-persona-mix.jsonl` | 4 | 33 min | `1cb91803` |
| 15 | mem-persona-final (no training) | `python -m memory.gate_scale <stage 14> <out> --found-scale 3` | 14 | | | | seconds | `b0eec71c` |

The chain took about 153 H200-hours.

## What the table does not show

- Stage 1 starts the adapters and the memory from scratch: no `--init_*` flags.
- Stage 2 samples 8 answers per episode with stage 1's model over the first 3 150 records (it skips the self-study
  records among them), in seven jobs of up to 450 records
  (`python -m memory.rollouts <stage 1> --records data/datasets/memory_long/train-retain.jsonl --start <s> --episodes 450
  --samples 8 --out rollouts.jsonl`), and `python -m memory.rollout_episodes */rollouts.jsonl --out
  data/datasets/memory_grpo/rollouts-cards-split.jsonl` turns them into 3 874 GRPO episodes. The sampling had no fixed
  seed, so the dataset repository ships that file as stage 3 read it.
- Stage 5 ran out of GPU memory at step 3 271 of its 14 500-step schedule. Stage 6 starts from its step-3 000 save.
  The recipe file was rewritten for stage 6, so stage 5's version is kept as `mini-memory-l3-key-long-stage5.yaml`.
- The headers of `mini-memory-l3-gate-key.yaml` and `mini-memory-l3-gate-grpo-text.yaml` name earlier parents. The
  parents in the table are the ones the submitted model came from.
- Stages 9 and 10 set `sharp_read: 30` and `sharp_read_floor: 0.5` in their recipes; stages 11 and 12 pass them on the
  command line.
- The training data were generated with the scripts in `memory/` (`people.py`, `profiles.py`, `written_texts.py`,
  `domain_texts.py`, `long_texts.py`, `study_texts.py`, `self_study.py`, `text_facts.py`, `ordinary_texts.py`,
  `key_mix.py`); `docs/memory.md` describes them.
- Stages 13 and 14 make Inkling-2-Mini usable as a chat that remembers: the user talks about themselves in the first
  person, with the assistant's replies, and later asks "What's my dog's name?". Their data:
  `python -m memory.persona_chats --episodes 6000 --split train --seed 7 --out train-persona.jsonl` (GPT-4o writes a
  chat from a drawn persona outline with questions, then reads it back, and a question stays only when that reading
  settles it; 5 613 episodes kept), `python -m memory.own_replies --questions 7000 --seed 3 --out own-replies.jsonl`
  (GPT-4o writes ordinary questions, Inkling-2-Mini answers them through Hugging Face's router; 5 901 kept),
  `python -m memory.own_replies --attach train-persona.jsonl --exchanges own-replies.jsonl --out
  train-persona-asked.jsonl`, and `python -m memory.replay_mix train-persona-asked.jsonl:0
  ../memory_key/train-key-gate-12k.jsonl:9000 --out train-persona-mix.jsonl`, which replays 9 000 episodes the model
  was trained on. `eval-persona.jsonl` is the same generator on held-out names (`--episodes 400 --split eval --seed
  101`).
- Stage 13 trains the adapters and the memory with the gate held open; stage 14 trains the gate alone, with ordinary
  questions and texts scored with the gate shut, so a first conversation runs as the base model would.
- Stage 15 scales the gate's `found` weights, the term that reads how much the memory holds under a token's query, by
  3. That term adds nothing with an empty memory, so a first conversation is unchanged token for token, and a later
  question whose fact is in the memory opens the gate more often. Stage 14 left the gate closed on part of those
  questions: on the first 48 episodes of the six short sets it answered 0.882, stage 13 0.926 and stage 15 0.932.
  Scales of 2 and 5 gave 0.927 and 0.928. Raising the gate's bias instead, which also opens it with an empty memory,
  broke first-day chat from a shift of 1.5 on.
