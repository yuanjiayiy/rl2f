# RL²F: Reinforcement Learning with Language Feedback

This recipe implements training inspired by **"Improving Interactive In-Context Learning from Natural Language Feedback"** ([arxiv.org/abs/2602.16066](https://arxiv.org/abs/2602.16066)).

This README covers **GSM8K** (math) training. For seismic verification (multimodal), see [seismo_readme.md](seismo_readme.md).

## Core Idea

Instead of single-turn RL on verifiable tasks (e.g., SPIN), RL²F uses **multi-turn didactic interactions**:

1. **Student** attempts the problem
2. **Verify** (e.g., math/code correctness)
3. If **wrong**: **Teacher** (conditioned on ground truth) provides natural language feedback **without revealing the answer**
4. **Student** tries again with the feedback
5. Repeat until correct or `max_turns`

The teacher uses **information asymmetry**: same model as student but with access to the correct answer. The paper shows this improves models' ability to incorporate language feedback in-context.

## Current Implementation

- **Single-turn mode** (`rl2f.max_turns=1`): Uses standard SPIN/DPO flow—equivalent to SPIN.
- **Multi-turn mode** (`rl2f.max_turns>1`): PPO/GRPO-style update across all assistant tokens.

### Building Blocks

| File | Purpose |
|------|---------|
| `teacher.py` | Teacher prompt templates + API teacher (Gemini/OpenAI/OpenRouter) |
| `verify.py` | Verification helpers using `compute_score` |
| `rl2f_loop.py` | Multi-turn loop; collects PPO trajectories; `rl2f_trajectories_to_ppo_batch` |
| `rl2f_trainer.py` | `RayRL2FTrainer` extending SPIN; `fit_rl2f()` entry point |

### Multi-Turn Loop (PPO/GRPO)

```
For each problem in batch:
  turn = 1
  prompt = problem
  while turn <= max_turns:
    generate 1 student response
    verify → reward = 1 if correct, 0 if wrong
    add trajectory (prompt, response, reward) to batch
    if wrong → API teacher feedback → append to prompt, turn++
    if correct → done
  compute GRPO advantages (group by problem)
  PPO update across all assistant tokens
```

## Usage

```bash
# Single-turn (SPIN-like)
bash recipe/rl2f/run_rl2f.sh

# Multi-turn (PPO/GRPO)
rl2f.max_turns=5
```

For seismic verification (multimodal), see [seismo_readme.md](seismo_readme.md).

## Configuration

Key config in `config/rl2f_trainer.yaml`:

```yaml
rl2f:
  max_turns: 5      # Teacher-student turns per problem
  teacher_temperature: 0.7
  student_temperature: 0.7
  teacher_model: null  # Optional: API teacher (e.g. gemini-3-flash-preview); keys from env

algorithm:
  adv_estimator: grpo  # GRPO advantage for multi-turn (group by problem)
  norm_adv_by_std_in_grpo: true
```

## Data Format

Same as SPIN/GSM8K: parquet with `prompt`, `reward_model.ground_truth`, `data_source`.

Example paths (from `run_rl2f.sh`): `$HOME/data/gsm8k/train.parquet`, `$HOME/data/gsm8k/test.parquet`.

## References

- [Improving Interactive In-Context Learning from Natural Language Feedback](https://arxiv.org/abs/2602.16066) (Klissarov et al., 2025)
- [SPIN: Self-Play Fine-Tuning](https://arxiv.org/abs/2401.01335) (Chen et al., 2024)
