import os
import argparse
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="./fineweb_data")
    parser.add_argument("--train_tokens", type=int, default=1_500_000_000)
    parser.add_argument("--val_tokens", type=int, default=10_000_000)
    parser.add_argument("--chunk_size", type=int, default=500_000)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    train_path = os.path.join(args.output_dir, "fineweb_edu_train.bin")
    val_path = os.path.join(args.output_dir, "fineweb_edu_val.bin")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    eot_token = tokenizer.eos_token_id

    # Stream FineWeb-Edu sample-10BT directly to avoid filling local disk
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    print("Streaming and tokenizing FineWeb-Edu...")

    for split_name, split_path, target_tokens in [
        ("validation", val_path, args.val_tokens),
        ("train", train_path, args.train_tokens),
    ]:
        print(f"Generating {split_name} binary ({target_tokens:,} tokens) -> {split_path}")
        tokens_collected = 0
        token_buffer = []

        with open(split_path, "wb") as f, tqdm(total=target_tokens, unit="tokens") as pbar:
            for sample in dataset:
                text = sample.get("text", "")
                if not text:
                    continue

                token_ids = tokenizer.encode(text)
                token_ids.append(eot_token)
                token_buffer.extend(token_ids)

                if len(token_buffer) >= args.chunk_size:
                    chunk = np.array(token_buffer[: args.chunk_size], dtype=np.uint16)
                    f.write(chunk.tobytes())
                    tokens_collected += len(chunk)
                    pbar.update(len(chunk))
                    token_buffer = token_buffer[args.chunk_size :]

                if tokens_collected >= target_tokens:
                    break

            if token_buffer and tokens_collected < target_tokens:
                remaining = target_tokens - tokens_collected
                chunk = np.array(token_buffer[:remaining], dtype=np.uint16)
                f.write(chunk.tobytes())
                pbar.update(len(chunk))

    print("Dataset tokenization complete.")


if __name__ == "__main__":
    main()
