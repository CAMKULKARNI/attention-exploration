import os
import re
import glob
import json
import argparse
import numpy as np

# Force JAX to execute purely on CPU so this script never competes with the active GPU training run
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
from operators import CausalLM, Config

LOG_DIR = "./ablation_logs"
log_files = glob.glob(os.path.join(LOG_DIR, "*_logs.json"))

parser = argparse.ArgumentParser()
parser.add_argument("--include_bottleneck", action="store_true")
args = parser.parse_args()


# Fallback tokenizer stub to eliminate network/hub latency
class TokenizerStub:
    vocab_size = 50257
    pad_token_id = 50256


config_obj = Config(TokenizerStub())
SEQ_LEN = 512


def parse_exp_config(exp_name: str):
    pattern = r"^Exp_L(?P<layers>\d+)_Q(?P<q>true|false)_K(?P<k>true|false)_V(?P<v>true|false)_ActMode(?P<act_mode>[a-zA-Z]+)_(?P<mode>MHA|GQA)_(?P<nonlin>[a-zA-Z]+)$"
    match = re.match(pattern, exp_name)
    if not match:
        return None

    layers = int(match.group("layers"))
    use_q = match.group("q") == "true"
    use_k = match.group("k") == "true"
    use_v = match.group("v") == "true"
    act_mode = match.group("act_mode")
    is_gqa = match.group("mode") == "GQA"
    nonlin_type = match.group("nonlin")

    q_act = "none"
    k_act = "none"
    v_act = "none"

    if nonlin_type != "none":
        if act_mode == "all":
            q_act = k_act = v_act = nonlin_type
        elif act_mode == "qk":
            q_act = k_act = nonlin_type
        elif act_mode == "qv":
            q_act = v_act = nonlin_type
        elif act_mode == "kv":
            k_act = v_act = nonlin_type
        elif act_mode == "q":
            q_act = nonlin_type
        elif act_mode == "k":
            k_act = nonlin_type
        elif act_mode == "v":
            v_act = nonlin_type

    return {
        "num_layers": layers,
        "is_gqa": is_gqa,
        "use_q_proj": use_q,
        "use_k_proj": use_k,
        "use_v_proj": use_v,
        "q_act": q_act,
        "k_act": k_act,
        "v_act": v_act,
    }


# Cache parameter counts across identical model structures
param_cache = {}


def get_model_param_count(cfg: dict) -> int:
    cache_key = tuple(sorted(cfg.items()))
    if cache_key in param_cache:
        return param_cache[cache_key]

    model = CausalLM(
        vocab_size=config_obj.vocab_size,
        max_seq_len=SEQ_LEN,
        latent_dim=config_obj.d_model,
        num_heads=config_obj.num_heads,
        num_layers=cfg["num_layers"],
        num_kv_heads=config_obj.num_kv_heads,
        is_gqa=cfg["is_gqa"],
        use_q_proj=cfg["use_q_proj"],
        use_k_proj=cfg["use_k_proj"],
        use_v_proj=cfg["use_v_proj"],
        q_act=cfg["q_act"],
        k_act=cfg["k_act"],
        v_act=cfg["v_act"],
        use_causal_mask=True,
        deterministic=True,
    )

    dummy_input = jnp.zeros((1, SEQ_LEN), dtype=jnp.int32)
    # Trace the shape graph without allocating weights in RAM or VRAM
    shape_vars = jax.eval_shape(
        lambda: model.init(
            {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
            dummy_input,
            current_pos=0,
        )
    )
    total_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(shape_vars["params"]))
    param_cache[cache_key] = total_params
    return total_params


results = []

for file_path in log_files:
    exp_name = os.path.basename(file_path).replace("_logs.json", "")
    cfg = parse_exp_config(exp_name)
    if not cfg:
        continue

    records = []
    with open(file_path, "r") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if len(records) < 10:
        continue

    tail = records[-5:]
    val_ppls = [r["val_perplexity"] for r in tail]
    val_losses = [r["val_loss"] for r in tail]
    train_losses = [r["train_loss"] for r in tail]
    grad_norms = [r["grad_norm"] for r in records[10:]]

    mean_val_ppl = float(np.mean(val_ppls))
    gen_gap = max(0.0, float(np.mean(val_losses) - np.mean(train_losses)))
    perf_score = mean_val_ppl * (1.0 + gen_gap)

    grad_std = float(np.std(grad_norms))
    grad_max = float(np.max(grad_norms))

    if np.isnan(mean_val_ppl) or grad_max > 5.0:
        continue

    total_params = get_model_param_count(cfg)
    is_finished = records[-1]["opt_step"] >= 7250

    results.append(
        {
            "exp_name": exp_name,
            "params_m": total_params / 1e6,
            "mean_val_ppl": mean_val_ppl,
            "gen_gap": gen_gap,
            "perf_score": perf_score,
            "grad_max": grad_max,
            "status": "DONE" if is_finished else f"STEP {records[-1]['opt_step']}",
        }
    )

results.sort(key=lambda x: x["perf_score"])

header = f"{'Rank':<4} | {'Experiment Name':<58} | {'Params':<8} | {'Val PPL':<8} | {'Gap':<6} | {'Score':<8} | {'Max G':<6}"
print(header)
print("-" * len(header))

rank = 1
for r in results:
    if not args.include_bottleneck and r["exp_name"].endswith("bottleneck"):
        continue
    print(
        f"{rank:<4} | {r['exp_name']:<58} | {r['params_m']:>6.2f}M | "
        f"{r['mean_val_ppl']:>8.2f} | {r['gen_gap']:>6.3f} | {r['perf_score']:>8.2f} | "
        f"{r['grad_max']:>6.2f}"
    )
    rank += 1
