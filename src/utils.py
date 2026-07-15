# src/utils.py

import os
import random
import logging
import yaml
import numpy as np
import torch


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Load YAML config file and return as a Python dictionary.
    Using a config file (not hardcoded values) is a production best practice.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int) -> None:
    """
    Set random seeds for Python, NumPy, and PyTorch.
    This ensures experiments are reproducible — critical for research and debugging.
    Without this, results change every run, making comparisons meaningless.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Makes CUDA operations deterministic (slight speed tradeoff)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Automatically detect and return the best available device.
    CUDA (NVIDIA GPU) > MPS (Apple Silicon) > CPU
    This makes the code portable across machines.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    print(f"[INFO] Using device: {device}")
    return device


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Configure a logger that writes to both console and a log file.
    In production, you always log — never just use print statements.
    Logs help debug issues in training runs that you weren't watching.
    """
    os.makedirs("outputs", exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),                          # Print to console
            logging.FileHandler("outputs/training.log")      # Write to file
        ]
    )
    return logging.getLogger(__name__)


def create_output_dirs(config: dict) -> None:
    """
    Create all required output directories if they don't exist.
    Using exist_ok=True means this won't crash if folders already exist.
    """
    dirs = [
        config["paths"]["model_save_dir"],
        config["paths"]["plots_dir"],
        config["paths"]["gradcam_dir"],
        "outputs"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"[INFO] Directory ready: {d}")