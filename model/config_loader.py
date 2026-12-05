import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "training_config.yaml"
DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> DictConfig:
    """
    Load cfg from YAML using OmegaConf.

    Args:
        config_path: Path to YAML cfg file

    Returns:
        cfg: OmegaConf DictConfig object
    """
    # Load with OmegaConf
    cfg = OmegaConf.load(config_path)

    # 1. ENVIRONMENT VARIABLES
    if "setting" in cfg and "os_environ" in cfg.setting:
        for key, value in cfg.setting.os_environ.items():
            if value is not None:
                os.environ[key] = str(value)


    # 2. SET RANDOM SEED
    if "setting" in cfg and "seed" in cfg.setting:
        seed = cfg.setting.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


    # 3. VALIDATE REQUIRED FIELDS
    required_sections = ["model", "training", "dataset", "Trainer"]
    for section in required_sections:
        if section not in cfg:
            raise ValueError(f"Missing required section: {section}")

    required_model_keys = ["vocab_size", "emb_dim", "n_heads", "n_layers", "context_length"]
    for key in required_model_keys:
        if key not in cfg.model:
            raise ValueError(f"Missing required model cfg: {key}")

    return cfg


def get_model_config(config: DictConfig) -> dict:
    model_config = OmegaConf.to_container(config.model, resolve=True)
    model_config["dtype"] = DTYPE_MAP[model_config["dtype"]]
    return model_config
