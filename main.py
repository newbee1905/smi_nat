import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math

import triton
import triton.language as tl

import numpy as np
import time
from types import SimpleNamespace

from typing import Optional, Tuple

from norm import RMSNorm
from positional_encoding import ComplexFoPE

print(f"PyTorch version: {torch.__version__}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
  print(f"Device name: {torch.cuda.get_device_name(device)}")

base_config = SimpleNamespace(
	batch_size=16,
	max_seq_len=512,
	n_heads=6,
	d_head=64,
	n_kv_heads=6,
	dropout=0.1, 
	is_causal=True,
	depth=8,
	d_model=512,
	rope=ComplexFoPE,
	norm=RMSNorm,
	vocab_size=50257,
)

