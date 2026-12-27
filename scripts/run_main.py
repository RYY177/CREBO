#!/usr/bin/env python3
"""Run the ALFWorld and WebShop main comparisons from a shared training protocol."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("grpo", "gigpo", "graphgpo", "hgpo", "crebo")
MODEL_IDS = {"1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "7b": "Qwen/Qwen2.5-7B-Instruct"}
TRAIN_SIZE = 16
VALIDATION_SIZE = 128


def method_overrides(method, benchmark):
    """Read Hydra arguments from the same recipe used to launch this method directly."""
    recipe = ROOT / "scripts" / benchmark / f"{method}.sh"
    result = subprocess.run(["bash", str(recipe), "--print-overrides"],
                            check=True, stdout=subprocess.PIPE, text=True)
    return result.stdout.splitlines()


def train_command(args, method, seed, job_dir, data_dir, credit_args):
    is_small = args.model_size == "1.5b"
    is_alfworld = args.benchmark == "alfworld"
    model_path = args.model_path or MODEL_IDS[args.model_size]
    mini_batch = 256 if is_alfworld and is_small else 64
    micro_batch = (32 if is_alfworld else 8) if is_small else 4
    tensor_parallel = (1 if is_alfworld else 2) if is_small else 4
    log_prob_micro_batch = 32 if is_alfworld and is_small else 16

    return [
        sys.executable, "-m", "recipe.GraphGPO.main_graphgpo",
        "--config-name", "main_trainer",
        *credit_args,
        "algorithm.use_kl_in_reward=False",
        "algorithm.filter_groups.enable=False",
        "reward_model.reward_manager=episode",
        f"data.train_files={json.dumps(str(data_dir / 'text/train.parquet'))}",
        f"data.val_files={json.dumps(str(data_dir / 'text/test.parquet'))}",
        f"data.train_batch_size={TRAIN_SIZE}",
        f"data.val_batch_size={VALIDATION_SIZE}",
        f"++data.seed={seed}",
        f"data.max_prompt_length={2048 if is_alfworld else 5120}",
        "data.max_response_length=512",
        "data.filter_overlong_prompts=True",
        "data.truncation=error",
        "data.return_raw_chat=True",
        f"actor_rollout_ref.model.path={json.dumps(model_path)}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={mini_batch}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro_batch}",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.01",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={is_alfworld or not is_small}",
        "actor_rollout_ref.actor.use_invalid_action_penalty=True",
        "actor_rollout_ref.actor.invalid_action_penalty_coef=0.1",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={log_prob_micro_batch}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={tensor_parallel}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={0.6 if is_small and not is_alfworld else 0.5}",
        "actor_rollout_ref.rollout.enable_chunked_prefill=False",
        "actor_rollout_ref.rollout.enforce_eager=False",
        "actor_rollout_ref.rollout.free_cache_engine=False",
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.4",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={log_prob_micro_batch}",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        f"env.env_name={'alfworld/AlfredTWEnv' if is_alfworld else 'webshop/WebAgentTextEnv'}",
        f"env.seed={seed}",
        f"env.max_steps={50 if is_alfworld else 15}",
        "env.history_length=2",
        "env.alfworld.eval_dataset=eval_in_distribution",
        "env.webshop.observation_mode=text_rich",
        "env.webshop.use_small=True",
        "env.webshop.human_goals=False",
        "env.rollout.n=8",
        f"env.resources_per_worker.num_cpus={0.1 if is_small else 0.2}",
        "trainer.critic_warmup=0",
        "++ray_init.address=local",
        "trainer.logger=[console,wandb]",
        f"trainer.project_name=crebo_{args.benchmark}_{args.model_size}",
        f"trainer.experiment_name={method}_seed{seed}",
        "trainer.n_gpus_per_node=8",
        "trainer.nnodes=1",
        "trainer.save_freq=-1",
        "trainer.test_freq=5",
        "trainer.total_epochs=150",
        "trainer.total_training_steps=150",
        "trainer.resume_mode=disable",
        "trainer.val_before_train=True",
        "trainer.val_only=False",
        f"trainer.default_local_dir={json.dumps(str(job_dir / 'checkpoints'))}",
        f"hydra.run.dir={json.dumps(str(job_dir / 'hydra'))}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("alfworld", "webshop"))
    parser.add_argument("--model-size", choices=MODEL_IDS, required=True)
    parser.add_argument("--method", choices=(*METHODS, "all"), required=True)
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", choices=range(1, 6),
                        default=[1, 2, 3, 4, 5], help="Default: 1 2 3 4 5.")
    parser.add_argument("--model-path", help="Override the default Hugging Face model ID with local weights.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"),
                        help="Outputs go under DIR/BENCHMARK/SIZE/METHOD/seedN (default: ./runs).")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without writing files or starting Ray.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Each seed must appear only once.")
    if args.model_path and Path(args.model_path).expanduser().exists():
        args.model_path = str(Path(args.model_path).expanduser().resolve())

    methods = METHODS if args.method == "all" else (args.method,)
    credit_args = {method: method_overrides(method, args.benchmark) for method in methods}
    output = args.output_dir.expanduser().resolve() / args.benchmark / args.model_size
    jobs = [(method, seed, output / method / f"seed{seed}") for method in methods for seed in args.seeds]
    if not args.dry_run:
        for _, _, job_dir in jobs:
            if job_dir.exists():
                parser.error(f"Run directory already exists: {job_dir}. Choose a new --output-dir.")

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN" if args.benchmark == "alfworld" else "XFORMERS")
    if args.benchmark == "webshop":
        env.setdefault("VLLM_USE_V1", "0")
    for method, seed, job_dir in jobs:
        data_dir = job_dir / "data"
        prepare = [
            sys.executable, "-m", "examples.data_preprocess.prepare",
            "--mode", "text", "--local_dir", str(data_dir),
            "--train_data_size", str(TRAIN_SIZE), "--val_data_size", str(VALIDATION_SIZE),
        ]
        train = train_command(args, method, seed, job_dir, data_dir, credit_args[method])
        print(f"# {args.benchmark} {args.model_size} {method} seed={seed}", flush=True)
        print("prepare:", shlex.join(prepare), flush=True)
        print("train:", shlex.join(train), flush=True)
        if not args.dry_run:
            job_dir.mkdir(parents=True, exist_ok=False)
            (data_dir / "text").mkdir(parents=True)
            job_env = {**env, "WANDB_DIR": str(job_dir)}
            subprocess.run(prepare, check=True, cwd=ROOT, env=job_env)
            # Isolate Ray's local-cluster discovery and temporary sockets when
            # multiple experiments run on different GPU allocations of a host.
            with TemporaryDirectory(prefix="crebo-", dir=env.get("RAY_TMPDIR")) as ray_dir:
                subprocess.run(train, check=True, cwd=ROOT, env={**job_env, "RAY_TMPDIR": ray_dir})


if __name__ == "__main__":
    main()
