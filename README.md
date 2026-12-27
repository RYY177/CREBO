# CREBO: Cross-Rollout Empirical Bellman Optimization for Long-Horizon Agentic Reinforcement Learning

[CREBO](recipe/crebo/core_crebo.py) merges same-task rollouts into a finite empirical process over shared anchors and solves its behaviour-policy Bellman fixed point to assign step-level credit to individual actions. [Paper](https://arxiv.org/abs/2609.35082)

## Setup

Use a separate Linux CUDA environment for each benchmark.

<details>
<summary>ALFWorld (Python 3.12, PyTorch 2.8.0)</summary>

```bash
python -m pip install -e '.[alfworld]'
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
alfworld-download -f
```

To reuse existing games, set `ALFWORLD_DATA` instead of running `alfworld-download`.

</details>

<details>
<summary>WebShop (Python 3.10, PyTorch 2.6.0, CUDA 12.4)</summary>

```bash
conda install -c conda-forge openjdk=11 faiss-cpu
python -m pip install -e '.[webshop]'
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
bash agent_system/environments/env_package/webshop/webshop/setup.sh --assets-only -d small
```

To reuse an existing catalog and index, set `WEBSHOP_ROOT` to the directory containing `data/` and `search_engine/indexes/`, then run `python -m spacy download en_core_web_sm`.

</details>

## Run

Run from the repository root on a single node with 8 GPUs:

```bash
bash scripts/alfworld/crebo.sh --model-size 1.5b --seed 1
bash scripts/webshop/crebo.sh --model-size 7b --seed 1
```

Both benchmarks support Qwen2.5-Instruct (`1.5b` or `7b`). For other methods, replace `crebo.sh` with `grpo.sh`, `gigpo.sh`, `graphgpo.sh`, or `hgpo.sh`.

- `--seed 1 2 3`: select seeds (default: 1 through 5).
- `--dry-run`: print commands without starting training.
- `--model-path PATH`: use local model weights.
- `--output-dir DIR`: set the output directory (default: `runs/`).

## Configuration

Edit [scripts/run_main.py](scripts/run_main.py) for shared settings such as GPU count, batch size, learning rate, and training steps. Method-specific settings are in [scripts/alfworld/](scripts/alfworld/) and [scripts/webshop/](scripts/webshop/).

For CREBO, set `algorithm.crebo.backup_depth` in the corresponding `crebo.sh` to `-1` for the exact empirical Bellman fixed point or a nonnegative integer for finite propagation depth. Use a different `--output-dir` for each depth.

## Citation

```bibtex
@misc{ren2026crebo,
  title         = {CREBO: Cross-Rollout Empirical Bellman Optimization for Long-Horizon Agentic Reinforcement Learning},
  author        = {Yangyang Ren and Haodong Zhu and Linlin Yang and Sheng Xu and Peichao Lai and Baochang Zhang},
  year          = {2026},
  eprint        = {2609.35082},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.35082}
}
```

## Acknowledgments

Built on [verl-agent](https://github.com/langfengQ/verl-agent), [verl](https://github.com/verl-project/verl), and [GraphGPO](https://github.com/langfengQ/verl-agent/tree/master/recipe/GraphGPO). See [LICENSE](LICENSE) and [Notice.txt](Notice.txt).
