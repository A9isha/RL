# CLAUDE.md

This file provides guidance for AI assistants working with the NeMo RL codebase.

## Project Overview

NeMo RL is NVIDIA's open-source, scalable post-training library for reinforcement learning on multimodal models (LLMs, VLMs). It supports training from 1 GPU to thousands of GPUs for models ranging from tiny to >100B parameters. Current release: v0.5.0.

**Key algorithms:** GRPO, GSPO, DAPO, SFT, DPO, RM, On-policy Distillation
**Key backends:** DTensor (PyTorch native), Megatron Core, vLLM, SGLang, HuggingFace

## Repository Structure

```
nemo_rl/                    # Main Python package
  algorithms/               # RL algorithms (grpo, dpo, sft, dapo, etc.)
  data/                     # Data loading, processing, datasets, packing
  distributed/              # Ray-based distributed training (virtual_cluster, worker_groups)
  environments/             # RL environments (math, code, VLM, games)
  experience/               # Rollout generation
  models/                   # Model backends (automodel, dtensor, megatron, generation)
    generation/             # Inference backends (vLLM, SGLang)
    policy/                 # Policy model abstractions
  evals/                    # Evaluation tools
  utils/                    # Checkpointing, config, logging utilities
examples/                   # Training scripts and configs
  configs/                  # Hydra YAML configurations
    recipes/                # Runnable recipe YAMLs (llm/, vlm/)
  converters/               # Model format converters (DCP<->HF, Megatron<->HF)
tests/
  unit/                     # Unit tests (requires 2+ GPUs)
  functional/               # Integration/functional tests
  test_suites/              # Nightly test suites with driver scripts
3rdparty/                   # Git submodules (Megatron-LM, Megatron-Bridge, AutoModel, Gym)
docs/                       # Sphinx documentation (design-docs/, guides/)
tools/                      # Development and utility scripts
research/                   # Research project templates
docker/                     # Dockerfiles
```

## Language & Runtime

- **Python 3.12+** (primary language)
- **Package manager:** `uv` (Astral) -- not pip
- **Configuration:** Hydra YAML files
- **Distributed:** Ray for cluster management and worker orchestration

## Essential Commands

### Running scripts

Always use `uv run` instead of activating a venv and calling `python`:
```bash
uv run examples/run_grpo.py
```

### Linting and formatting

```bash
# Run all pre-commit hooks (ruff lint/format + pyrefly type check + taplo TOML format)
uv run --group dev pre-commit run --all-files

# Ruff only (lint + format)
uv run --group dev ruff check --fix .
uv run --group dev ruff format .

# Type checking only
uv run --group dev pyrefly check
```

### Tests

```bash
# Unit tests (requires 2+ GPUs and Ray)
cd tests && bash run_unit.sh

# Run specific test file
cd tests && pytest unit/test_something.py

# Docker-based unit tests
bash tests/run_unit_in_docker.sh

# Docker-based functional tests
bash tests/run_functional_in_docker.sh
```

pytest is configured with: `--durations=15 -s -rA -x` (stop on first failure).

### Dependencies

```bash
# Sync base + dev dependencies
uv sync

# Sync with optional extras
uv sync --extra vllm
uv sync --extra mcore
uv sync --extra fsdp
uv sync --extra automodel
uv sync --extra sglang
```

## Code Style & Conventions

### Style guide

Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html). Key points:
- **4-space indentation**, no tabs
- **snake_case** for files, functions, variables; **PascalCase** for classes; **UPPER_SNAKE_CASE** for constants
- **Global variables** prefixed with `G_`: `G_MY_GLOBAL`
- **Numeric-leading variables** prefixed with `k_`: `k_99th_percentile`
- **Google-style docstrings** (Sphinx-compatible) for public interfaces
- **Line length:** 120 characters (ruff/black config)

### Configuration defaults -- critical rule

**YAML is the single source of truth for defaults.** Do not set non-`None` defaults in code for config values.

Forbidden:
```python
precision = policy_cfg.get("precision", "bfloat16")          # hidden default
def build_policy(policy_cfg, precision: str = "bfloat16"):    # parameter default
```

Required:
```python
precision: str = policy_cfg["precision"]   # expect it from YAML
```

Use `typing.NotRequired` in `TypedDict` for optional config attributes. New config keys must be documented and reflected in exemplar YAMLs under `examples/configs/*.yaml`.

### Error handling

- Limit `except` to the narrowest possible exception type (never bare `except:`)
- Keep `try` body minimal; use `else` blocks for the main logic

### Avoid reflection

Prefer explicit code over `*args`, `**kwargs`, `locals()`, or metaprogramming when functionality can be achieved directly.

### Markdown filenames

Use hyphens, never underscores, in `.md` filenames (enforced by pre-commit).

## Copyright Header

All Python and shell files under `nemo_rl/`, `examples/`, `tools/` (not `tests/`) must include:
```python
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

## Testing Conventions

### Test markers

- `@pytest.mark.mcore` -- requires Megatron Core extra
- `@pytest.mark.vllm` -- requires vLLM extra
- `@pytest.mark.sglang` -- requires SGLang extra
- `@pytest.mark.automodel` -- requires AutoModel extra
- `@pytest.mark.hf_gated` -- requires HuggingFace token for gated models
- `@pytest.mark.run_first` -- runs before other tests

### Coverage and Ray

Classes/functions decorated with `@ray.remote` must have `# pragma: no cover` because they run in separate Ray processes and aren't tracked by coverage:
```python
@ray.remote  # pragma: no cover
class MyActor:
    ...
```

### Adding nightly tests for new models

1. Add recipe YAML under `examples/configs/recipes/{llm,vlm}/`
2. Add driver script under `tests/test_suites/{llm,vlm}/`
3. Append the driver path to `tests/test_suites/nightly.txt`

Recipe naming pattern: `<algo>-<model>-<nodes>n<gpus>g-<strategy>[-modifiers][-long][.vN].yaml`

## CI/CD

GitHub Actions workflows with tiered test levels:
- **L0:** Unit tests + linting + docs build
- **L1:** L0 + functional tests
- **L2:** L1 + convergence tests

PRs require a `CI:L0`, `CI:L1`, or `CI:L2` label to trigger tests. Doc-only changes auto-detect. Merge queue and scheduled runs default to L1.

## Architecture Notes

- **Ray-based distribution:** `RayVirtualCluster` manages resources; `WorkerGroup` orchestrates actors
- **Backend abstraction:** `PolicyInterface` and `GenerationInterface` decouple algorithms from model backends
- **Environment interface:** Pluggable reward/score environments (math verification, code execution, VLM tasks, games)
- **Data pipeline:** `DatumSpec`, `DataConfig`, `BatchedDataDict` for efficient data distribution with sequence packing
- **Parallelism:** Supports Tensor Parallel, Pipeline Parallel, Sequence Parallel, Context Parallel, FSDP2
- **Process isolation:** Ray workers provide memory isolation and fault tolerance

## Commit Conventions

- Sign off all commits: `git commit --signoff -m "message"`
- PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) (enforced by CI)
- Design docs required for major features (new algorithms, parallelism techniques)
- Update `docs/index.md` when adding or renaming docs

## Key Files

| File | Purpose |
|------|---------|
| `pyproject.toml` | Project metadata, all dependencies, tool configs (ruff, pytest, coverage) |
| `uv.lock` | Locked dependency versions |
| `.pre-commit-config.yaml` | Pre-commit hooks (ruff, pyrefly, taplo, markdown naming, recipe minimization) |
| `pyrefly.toml` | Type checker config with per-file whitelist |
| `CODING_GUIDELINES.md` | Detailed coding standards |
| `CONTRIBUTING.md` | Contribution workflow |
| `examples/configs/*.yaml` | Exemplar configs (source of truth for defaults) |
| `examples/configs/recipes/` | Runnable recipe configs |
| `tools/config_cli.py` | Config minimization and validation tool |
