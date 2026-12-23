import os
import re
import glob
import json
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_async"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.70"

import jax
import jax.numpy as jnp
from flax import serialization

from operators import CausalLM, Config

CKPT_DIR = "./fineweb_checkpoints"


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

    q_act = k_act = v_act = "none"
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


def compute_choice_log_likelihood(apply_fn, params, tokenizer, context: str, continuation: str):
    ctx_ids = tokenizer.encode(context)
    full_ids = tokenizer.encode(context + continuation)

    # Continuation length in token units
    cont_len = len(full_ids) - len(ctx_ids)
    if cont_len <= 0:
        return -1e9, 1

    input_arr = jnp.array([full_ids[:-1]], dtype=jnp.int32)
    target_arr = jnp.array([full_ids[1:]], dtype=jnp.int32)

    logits, _ = apply_fn({"params": params}, input_arr, current_pos=0, caches=None)
    log_probs = jax.nn.log_softmax(logits[0], axis=-1)

    # Slice log probabilities corresponding to completion tokens
    cont_targets = target_arr[0, -cont_len:]
    cont_log_probs = log_probs[-cont_len:, :]
    selected_log_probs = jnp.take_along_axis(cont_log_probs, cont_targets[:, None], axis=-1).squeeze(-1)

    total_ll = float(jnp.sum(selected_log_probs))
    return total_ll, cont_len


def eval_arc_easy(apply_fn, params, tokenizer, num_samples=500):
    ds = load_dataset("ai2_arc", "ARC-Easy", split="test")
    correct = 0
    total = min(len(ds), num_samples)

    for i in range(total):
        item = ds[i]
        prompt = f"Question: {item['question']}\nAnswer:"
        labels = item["choices"]["label"]
        texts = item["choices"]["text"]
        answer_key = item["answerKey"]

        scores = []
        for text in texts:
            ll, length = compute_choice_log_likelihood(apply_fn, params, tokenizer, prompt, " " + text)
            scores.append(ll / length)

        pred_label = labels[int(np.argmax(scores))]
        if pred_label == answer_key:
            correct += 1

    return correct / total


def eval_piqa(apply_fn, params, tokenizer, num_samples=500):
    ds = load_dataset("ybisk/piqa", split="validation")
    correct = 0
    total = min(len(ds), num_samples)

    for i in range(total):
        item = ds[i]
        prompt = f"Goal: {item['goal']}\nSolution:"
        sol1 = " " + item["sol1"]
        sol2 = " " + item["sol2"]
        label = item["label"]

        ll1, len1 = compute_choice_log_likelihood(apply_fn, params, tokenizer, prompt, sol1)
        ll2, len2 = compute_choice_log_likelihood(apply_fn, params, tokenizer, prompt, sol2)

        pred = 0 if (ll1 / len1) > (ll2 / len2) else 1
        if pred == label:
            correct += 1

    return correct / total


def eval_hellaswag(apply_fn, params, tokenizer, num_samples=500):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    correct = 0
    total = min(len(ds), num_samples)

    for i in range(total):
        item = ds[i]
        prompt = f"{item['activity_label']}: {item['ctx']}"
        endings = item["endings"]
        label = int(item["label"])

        scores = []
        for end in endings:
            ll, length = compute_choice_log_likelihood(apply_fn, params, tokenizer, prompt, " " + end)
            scores.append(ll / length)

        if int(np.argmax(scores)) == label:
            correct += 1

    return correct / total


def main():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    config_obj = Config(tokenizer)
    ckpt_files = glob.glob(os.path.join(CKPT_DIR, "*_weights.msgpack"))

    print(f"Found {len(ckpt_files)} trained checkpoints for zero-shot evaluation.")
    results = []

    for ckpt_path in ckpt_files:
        exp_name = os.path.basename(ckpt_path).replace("_weights.msgpack", "")
        cfg = parse_exp_config(exp_name)
        if not cfg:
            continue

        print(f"Evaluating {exp_name}...")
        model = CausalLM(
            vocab_size=config_obj.vocab_size,
            max_seq_len=512,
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

        dummy_input = jnp.zeros((1, 512), dtype=jnp.int32)
        variables = model.init(
            {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
            dummy_input,
            current_pos=0,
        )

        with open(ckpt_path, "rb") as f:
            params = serialization.from_bytes(variables["params"], f.read())

        arc_acc = eval_arc_easy(model.apply, params, tokenizer)
        piqa_acc = eval_piqa(model.apply, params, tokenizer)
        hella_acc = eval_hellaswag(model.apply, params, tokenizer)

        avg_acc = (arc_acc + piqa_acc + hella_acc) / 3.0

        results.append(
            {
                "exp_name": exp_name,
                "arc_easy": arc_acc * 100,
                "piqa": piqa_acc * 100,
                "hellaswag": hella_acc * 100,
                "mean_acc": avg_acc * 100,
            }
        )

    results.sort(key=lambda x: x["mean_acc"], reverse=True)

    header = f"{'Rank':<4} | {'Experiment Name':<58} | {'ARC-E':<7} | {'PIQA':<7} | {'Hella':<7} | {'Mean Acc'}"
    print("\n" + header)
    print("-" * len(header))
    for i, r in enumerate(results, 1):
        print(
            f"{i:<4} | {r['exp_name']:<58} | {r['arc_easy']:>5.2f}% | {r['piqa']:>5.2f}% | {r['hellaswag']:>5.2f}% | {r['mean_acc']:>6.2f}%"
        )

    with open(os.path.join(CKPT_DIR, "downstream_benchmark_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
