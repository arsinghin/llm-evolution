import json
import os
from itertools import islice
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

OUT_DIR = "data/frozen_fineweb_edu_100m"
VOCAB_SIZE = 8192
VAL_RESERVE_DOCS = 5_000      # Reserved strictly for validation (zero leakage)
TOKENIZER_DOCS = 15_000       # Train-split docs used to learn BPE merges
TARGET_VAL_TOKENS = 2_000_000
TARGET_TRAIN_TOKENS = 100_000_000
FLUSH_EVERY = 1_000_000       # Flush every 1M tokens to keep RAM usage low

os.makedirs(OUT_DIR, exist_ok=True)


def stream_fineweb():
    return load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )


def main():
    # 1. Train & freeze Byte-Level BPE tokenizer on train-split docs only
    tok_path = os.path.join(OUT_DIR, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"Training {VOCAB_SIZE}-vocab Byte-Level BPE tokenizer...")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=["<|endoftext|>", "<|pad|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        train_sample = islice(
            stream_fineweb(), VAL_RESERVE_DOCS, VAL_RESERVE_DOCS + TOKENIZER_DOCS
        )
        tokenizer.train_from_iterator(
            (row["text"] for row in train_sample), trainer=trainer
        )
        tokenizer.save(tok_path)
    else:
        print(f"Loaded existing tokenizer from {tok_path}")
        tokenizer = Tokenizer.from_file(tok_path)

    eot_id = tokenizer.token_to_id("<|endoftext|>")
    pad_id = tokenizer.token_to_id("<|pad|>")

    # 2. Build val.bin strictly from docs [0, VAL_RESERVE_DOCS)
    print("Writing val.bin (~2M tokens)...")
    val_tokens = []
    val_bytes = 0
    val_docs = 0

    for row in islice(stream_fineweb(), 0, VAL_RESERVE_DOCS):
        text = row["text"]
        ids = tokenizer.encode(text).ids + [eot_id]
        val_tokens.extend(ids)
        val_bytes += len(text.encode("utf-8"))
        val_docs += 1
        if len(val_tokens) >= TARGET_VAL_TOKENS:
            break

    val_arr = np.array(val_tokens, dtype=np.uint16)
    val_path = os.path.join(OUT_DIR, "val.bin")
    val_arr.tofile(val_path)
    actual_val_tokens = len(val_arr)
    del val_tokens, val_arr

    # 3. Build train.bin strictly from docs [VAL_RESERVE_DOCS, ...)
    print("Writing train.bin (100M tokens)...")
    train_path = os.path.join(OUT_DIR, "train.bin")
    written = 0
    buf = []

    with open(train_path, "wb") as f, tqdm(total=TARGET_TRAIN_TOKENS, unit="tok") as pbar:
        for row in islice(stream_fineweb(), VAL_RESERVE_DOCS, None):
            ids = tokenizer.encode(row["text"]).ids + [eot_id]
            remaining = TARGET_TRAIN_TOKENS - written - len(buf)
            if len(ids) >= remaining:
                buf.extend(ids[:remaining])
                np.array(buf, dtype=np.uint16).tofile(f)
                pbar.update(len(buf))
                written += len(buf)
                buf.clear()
                break

            buf.extend(ids)
            if len(buf) >= FLUSH_EVERY:
                np.array(buf, dtype=np.uint16).tofile(f)
                pbar.update(len(buf))
                written += len(buf)
                buf.clear()

    # 4. Save frozen metadata
    meta = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "eot_id": eot_id,
        "pad_id": pad_id,
        "train_tokens": written,
        "val_tokens": actual_val_tokens,
        "val_bytes": val_bytes,
        "val_docs": val_docs,
        "seed": 42,
    }
    meta_path = os.path.join(OUT_DIR, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # 5. Built-in sanity check
    train_mm = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_mm = np.memmap(val_path, dtype=np.uint16, mode="r")
    assert int(train_mm[:100_000].max()) < VOCAB_SIZE, "Token ID out of vocab range!"
    assert int(val_mm.max()) < VOCAB_SIZE, "Val token ID out of vocab range!"

    print("\n--- Sanity Check Passed ---")
    print(f"Train tokens: {len(train_mm):,} | Val tokens: {len(val_mm):,} | Val bytes: {val_bytes:,}")
    print("Sample decoded val text:", repr(tokenizer.decode(val_mm[:40].tolist())))
    print("Frozen artifacts saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
