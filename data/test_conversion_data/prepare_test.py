from pathlib import Path
import os
from model.config_loader import load_config
from model.tokenizer import load_tokenizer
from datasets import Dataset, load_dataset

NUM_PROC = max(1, os.cpu_count()// 2)

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from model.tokenizer import Qwen3Tokenizer


# DATASET_NAME = "Skylion007/openwebtext"
DATASET_NAME = "HuggingFaceFW/fineweb-edu"
# OUTPUT_DIR = Path("./data/openweb")
CACHE_DIR = Path("./data/hf_cache")

# TRAIN_BIN = OUTPUT_DIR / "train.bin"
# VAL_BIN = OUTPUT_DIR / "val.bin"

VAL_RATIO = 0.01
SEED = 2000
# NUM_PROC = 8
TOTAL_BATCHES_TO_WRITE = 1024




def process(example, tokenizer):
    ids = tokenizer.encode_document(example["text"])
    return {"ids": ids, "len": len(ids)}


# def choose_dtype(tokenized_split):
#     max_token_id = 0
#     for ids in tokenized_split["ids"]:
#         if ids:
#             local_max = max(ids)
#             if local_max > max_token_id:
#                 max_token_id = local_max
#     return np.uint16 if max_token_id < 2**16 else np.uint32


def write_split_to_bin(dset, out_path: Path):
    arr_len = np.sum(dset["len"], dtype=np.uint64)
    if arr_len == 0:
        raise ValueError(f"{out_path.name}: tokenized split is empty")

    dtype = np.uint16
    arr = np.memmap(out_path, dtype=dtype, mode="w+", shape=(arr_len,))
    num_shards = min(TOTAL_BATCHES_TO_WRITE, len(dset))


    idx = 0
    for batch_idx in tqdm(range(num_shards), desc=f"writing {out_path.name}"):
        shard = dset.shard(
            num_shards=num_shards,
            index=batch_idx,
            contiguous=True,
        ).with_format("numpy")

        if len(shard) == 0:
            continue

        arr_batch = np.concatenate(shard["ids"])
        arr[idx: idx + len(arr_batch)] = arr_batch
        idx += len(arr_batch)

    arr.flush()
    print(f"wrote {out_path} with {arr_len:,} tokens and dtype={dtype}")


if __name__ == "__main__":
    config = load_config()
    tokenizer = load_tokenizer(config)

    train_bin = Path(config.dataset.train_bin_path)
    val_bin = Path(config.dataset.val_bin_path)
    for path in (train_bin, val_bin):
        path.parent.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # dataset = load_dataset(DATASET_NAME, cache_dir=str(CACHE_DIR))
    # splits = dataset["train"].train_test_split(
    #     test_size=VAL_RATIO,
    #     seed=SEED,
    #     shuffle=True,
    # )
    stream = load_dataset(
        DATASET_NAME , 
        name = "sample-10BT", 
        split= "train", 
        streaming = True , 
    )
    sample   = stream.shuffle(seed=SEED , buffer_size = 10_000).take(50_000)
    dataset = Dataset.from_dict( {"text" : [row["text"] for row in sample ]})
    splits  = dataset.train_test_split(
        test_size = VAL_RATIO , 
        seed=SEED , 
        shuffle = True 
    )

    tokenized = splits.map(
        process,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=["text"],
        desc="Tokenizing with Liquid",
        num_proc=NUM_PROC,
    )

    write_split_to_bin(tokenized["train"], train_bin)
    write_split_to_bin(tokenized["test"], val_bin)