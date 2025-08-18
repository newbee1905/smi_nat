import os
import gc
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import random

import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import time

from types import SimpleNamespace
from typing import Optional, Tuple, List, Union

from torch.utils.data import Dataset, DataLoader, random_split
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

from tokenizers import Tokenizer, Regex, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import json
from torch.utils.tensorboard import SummaryWriter

def set_seed(seed: int):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)

	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False

set_seed(0)

# Based on https://github.com/CyndxAI/QKNorm/blob/main/QKNorm/layers.py
class QKNorm(nn.Module):
	def __init__(self, d_head: int, max_seq_len: int, eps: float = 1e-4):
		super().__init__()
		self.eps = eps

		# QK Norm paper will apply the gain scale after matrix multiplication
		# between q and k
		# Due to the usage of optimised scaled_dot_production from torch
		# using our gain would be not possible, by making the gain to be
		# sqrt_q we would have new formula
		# (sqrt_q * Q) * (sqrt_q * K)_T
		# = (sqrt_q * Q) * (sqrt_q * K_T)
		# = q * (Q . K_T)

		# gain_ = np.log2(max_seq_len ** 2 - max_seq_len)
		val = float(max_seq_len * max_seq_len - max_seq_len)

		# in case of numerically invalid values
		if val < 1.0:
			val = 2.0

		init_gain = math.sqrt(math.log2(val))
		self.gain = nn.Parameter(torch.tensor(init_gain))

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		l2_norm_sq = x.pow(2).sum(dim=-1, keepdim=True)
		inv_norm = torch.rsqrt(l2_norm_sq + self.eps)

		out = x * inv_norm * self.gain

		return out

# RMSNorm from gemma
# https://github.com/google/gemma_pytorch/blob/main/gemma/model.py
class RMSNorm(nn.Module):
	def __init__(
		self,
		dim: int,
		eps: float = 1e-4,
		add_unit_offset: bool = True,
	):
		super().__init__()

		self.register_buffer("eps", torch.tensor(float(eps)))
		self.add_unit_offset = add_unit_offset
		self.weight = nn.Parameter(torch.zeros(dim))

	def forward(self, x):
		# Llama does x.to(float16) * w whilst Gemma2 is (x * w).to(float16)
		# See https://github.com/huggingface/transformers/pull/29402

		variance = x.pow(2).mean(dim=-1, keepdim=True)
		out = x * torch.rsqrt(variance + self.eps)

		if self.add_unit_offset:
			out = out * (1 + self.weight)
		else:
			out = out * self.weight

		return out

class Attention(nn.Module):
	def __init__(self, config):
		super().__init__()

		self.d_model = config.d_model
		self.n_heads = config.n_heads
		self.d_head = self.d_model // self.n_heads

		self.n_kv_heads = (
			config.n_heads if config.n_kv_heads == 0 else config.n_kv_heads
		)

		assert self.n_heads % self.n_kv_heads == 0
		self.n_q_per_kv = self.n_heads // self.n_kv_heads

		self.q_proj = nn.Linear(self.d_model, self.d_head * self.n_heads)
		self.k_proj = nn.Linear(self.d_model, self.d_head * self.n_kv_heads)
		self.v_proj = nn.Linear(self.d_model, self.d_head * self.n_kv_heads)

		self.proj = nn.Linear(self.d_model, self.d_model)
		self.attn_dropout = nn.Dropout(config.dropout)
		self.res_dropout = nn.Dropout(config.dropout)

		self.qk_norm = QKNorm(self.d_head, config.max_seq_len) if getattr(config, "use_qk_norm", False) else None
		self.is_causal = config.is_causal

		self.rope = config.rope_obj

	def forward(self, query: torch.Tensor, mask: torch.Tensor = None, rope = True) -> torch.Tensor:
		bsz, seq_len, _ = query.shape

		k = self.k_proj(query)
		q = self.q_proj(query)
		v = self.v_proj(query)

		q = q.view(bsz, seq_len, self.n_heads, self.d_head)
		k = k.view(bsz, seq_len, self.n_kv_heads, self.d_head)
		v = v.view(bsz, seq_len, self.n_kv_heads, self.d_head)

		if rope:
			q = self.rope(q)
			k = self.rope(k)

		q = q.transpose(1, 2)
		k = k.transpose(1, 2)
		v = v.transpose(1, 2)

		# Grouped Query Attention
		if self.n_kv_heads != self.n_heads:
			k = k.repeat_interleave(self.n_q_per_kv, dim=1)
			v = v.repeat_interleave(self.n_q_per_kv, dim=1)

		if self.qk_norm is not None:
			q = self.qk_norm(q)
			k = self.qk_norm(k)

		output = F.scaled_dot_product_attention(
			q, k, v,
			attn_mask=None,
			dropout_p=self.attn_dropout.p if self.training else 0.0,
			is_causal=self.is_causal,
			scale=1.0 if self.qk_norm is not None else None
		)

		output = output.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

		output = self.proj(output)
		output = self.res_dropout(output)

		return output

class ComplexRoPE(nn.Module):
	def __init__(self, d_head: int, max_seq_len: int = 4096, theta: float = 10000.0):
		super().__init__()
		self.d_head = d_head
		self.d_half = d_head // 2
		self.max_seq_len = max_seq_len
		self.theta = theta

		inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
		self.register_buffer("inv_freq", inv_freq, persistent=False)

		self._cached_seq_len = 0
		self.register_buffer("freqs_cis", None, persistent=False)

		if max_seq_len > 0:
			self._update_cache(max(max_seq_len, 16), self.inv_freq.device)

	@torch.compiler.disable
	def _update_cache(self, seq_len: int, device: torch.device):
		if seq_len <= self._cached_seq_len:
			return

		new_seq_len = max(seq_len, int(seq_len * 1.25), self._cached_seq_len * 2)

		t = torch.arange(new_seq_len, device=device, dtype=torch.float32)
		freqs = torch.outer(t, self.inv_freq)

		self.freqs_cis = torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64)
		self._cached_seq_len = new_seq_len

	@torch.compiler.disable
	def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> torch.Tensor:
		if seq_len is None:
			seq_len = x.shape[1]

		if seq_len > self._cached_seq_len:
			self._update_cache(seq_len, self.freqs_cis.device)

		freqs_cis = self.freqs_cis[:seq_len].unsqueeze(0).unsqueeze(2)

		# x_complex = torch.view_as_complex(x_reshaped)
		x_complex = torch.view_as_complex(
			x.float().view(*x.shape[:-1], self.d_half, 2)
		)

		x_rotated = x_complex * freqs_cis
		x_out = torch.view_as_real(x_rotated).flatten(-2)

		return x_out.to(x.dtype)

class ComplexFoPE(ComplexRoPE):
	def __init__(
		self, d_head: int, max_seq_len: int = 4096, theta: float = 10000.0,
		d_fourier: int = 16, fourier_variance: float = 0.3,
	):
		super().__init__(d_head, max_seq_len=0, theta=theta)

		self.d_fourier = d_fourier
		self.fourier_variance = fourier_variance

		floor_freq = (2 * math.pi) / max_seq_len
		base_inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
		base_freqs_val = 1.0 / base_inv_freq

		# Clip undertrained (low) frequencies to zero
		base_inv_freq[base_freqs_val < floor_freq] = 0.0

		# Create random coefficients for the Fourier series
		fourier_coef = torch.randn(self.d_half, d_fourier, dtype=torch.float32) * fourier_variance
		# Create frequencies for the harmonic components
		harmonic_inv_freq = torch.linspace(0, 1, d_fourier, dtype=torch.float32)

		self.register_buffer("inv_freq", base_inv_freq, persistent=False)
		self.register_buffer("fourier_coef", fourier_coef, persistent=False)
		self.register_buffer("harmonic_inv_freq", harmonic_inv_freq, persistent=False)

		if max_seq_len > 0:
			self._update_cache(max(max_seq_len, 16), self.inv_freq.device)

	@torch.compiler.disable
	def _update_cache(self, seq_len: int, device: torch.device):
		if seq_len <= self._cached_seq_len:
			return

		new_seq_len = int(max(seq_len, math.ceil(seq_len * 1.25), max(1, self._cached_seq_len * 2)))
		t = torch.arange(seq_len, device=device, dtype=torch.float32)

		base_inv_freq = self.inv_freq.to(torch.float32)
		fourier_coef = self.fourier_coef.to(torch.float32)
		harmonic_inv_freq = self.harmonic_inv_freq.to(torch.float32)

		# Calculate floor frequency: components below this are undertrained
		floor_freq = (2 * math.pi) / seq_len
		base_freqs_val = 1.0 / base_inv_freq

		# Clip undertrained frequencies to zero
		base_inv_freq[base_freqs_val < floor_freq] = 0

		# Base rotational components (from clipped frequencies)
		base_freqs = torch.outer(t, base_inv_freq)
		base_cos = base_freqs.cos().to(device)
		base_sin = base_freqs.sin().to(device)

		# Create harmonic frequencies for the series
		harmonic_freqs = torch.outer(t, harmonic_inv_freq)

		# (seq_len, d_fourier)
		harmonic_cos = torch.cos(harmonic_freqs).to(device)
		harmonic_sin = torch.sin(harmonic_freqs).to(device)

		# Calculate harmonic contribution using pre-defined random coefficients
		# This adds the sum(a_w * e^(i*w*n)) term
		# Apply coefficients: (seq_len, d_fourier) @ (d_head//2, d_fourier).T -> (seq_len, d_head//2)
		harmonic_cos_contrib = harmonic_cos @ fourier_coef.T
		harmonic_sin_contrib = harmonic_sin @ fourier_coef.T

		# Combine base rotation with harmonic components
		final_cos = base_cos + harmonic_cos_contrib
		final_sin = base_sin + harmonic_sin_contrib

		# Create the complex number cache (R = cos + i*sin)
		# The forward pass will multiply the input by this complex number.
		self.freqs_cis = torch.complex(final_cos, final_sin).to(device, dtype=torch.complex64)
		self._cached_seq_len = new_seq_len

class MLP(nn.Module):
	def __init__(self, config):
		super().__init__()
		d_ff = int(4 * config.d_model * 2 / 3)
		self.fc1 = nn.Linear(config.d_model, d_ff * 2)
		self.fc2 = nn.Linear(d_ff, config.d_model)
		self.dropout = nn.Dropout(config.dropout)

	def forward(self, x):
		x, gate = self.fc1(x).chunk(2, dim=-1)
		x = F.silu(x) * gate
		x = self.fc2(x)
		x = self.dropout(x)
		return x

class Block(nn.Module):
	def __init__(self, config):
		super().__init__()
		self.attn_norm = config.norm(config.d_model)
		self.attn = Attention(config)
		self.attn_layer_scale = nn.Parameter(torch.ones(config.d_model) * 1e-4)
		self.attn_dropout = nn.Dropout(config.dropout)

		self.ff_norm = config.norm(config.d_model)
		self.ff_layer_scale = nn.Parameter(torch.ones(config.d_model) * 1e-4)
		self.ff = MLP(config)
		self.ff_dropout = nn.Dropout(config.dropout)

	def forward(self, x):
		x = x + self.attn_dropout(self.attn(self.attn_norm(x))) * self.atnn_layer_scale
		x = x + self.ff_dropout(self.ff(self.ff_norm(x))) * self.atnn_layer_scale

		return x

class SBOHead(nn.Module):
	def __init__(self, config):
		super().__init__()
		self.input_dim = config.d_model * 2 + config.sbo_pos_emb_dim

		self.fc1 = nn.Linear(self.input_dim, config.d_model)
		self.ln1 = config.norm(config.d_model)
		self.fc2 = nn.Linear(config.d_model, config.d_model)
		self.ln2 = config.norm(config.d_model)

	def forward(self, x):
		h1 = self.ln1(F.silu(self.fc1(x)))
		h2 = self.ln2(F.silu(self.fc2(h1)))

		return h2

class SmilesTransformer(nn.Module):
	def __init__(self, config):
		super().__init__()
		self.config = config
		self.d_head = config.d_model // config.n_heads
		config.rope_obj = config.rope(self.d_head, config.max_seq_len)

		self.emb = nn.Embedding(config.vocab_size, config.d_model)
		self.dropout = nn.Dropout(config.dropout)
		self.blocks = nn.ModuleList([Block(config) for _ in range(config.depth)])
		self.ln_final = nn.LayerNorm(config.d_model)
		self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

		self.sbo_head = SBOHead(config)
		self.sbo_pos_embeddings = nn.Embedding(config.max_span_len, config.sbo_pos_emb_dim)

	def forward(self, input_ids, span_boundary_indices=None, sbo_labels=None):
		bsz, seq_len = input_ids.size()
		emb = self.emb(input_ids)
		sequence_output = self.dropout(emb)

		for block in self.blocks:
			sequence_output = block(sequence_output)

		sequence_output = self.ln_final(sequence_output)

		mlm_logits = self.lm_head(sequence_output)

		sbo_logits = None
		if span_boundary_indices:
			batch_indices, start_indices, end_indices, span_lens = [], [], [], []
			for i, boundaries in enumerate(span_boundary_indices):
				for start, end, span_len in boundaries:
					if span_len > 0:
						batch_indices.append(i)
						start_indices.append(start)
						end_indices.append(end)
						span_lens.append(span_len)

			if batch_indices:
				device = sequence_output.device
				batch_indices = torch.tensor(batch_indices, device=device)
				start_indices = torch.tensor(start_indices, device=device)
				end_indices = torch.tensor(end_indices, device=device)
				span_lens_tensor = torch.tensor(span_lens, device=device)

				left_boundary_vecs = sequence_output[batch_indices, start_indices]
				right_boundary_vecs = sequence_output[batch_indices, end_indices]

				left_expanded = torch.repeat_interleave(left_boundary_vecs, repeats=span_lens_tensor, dim=0)
				right_expanded = torch.repeat_interleave(right_boundary_vecs, repeats=span_lens_tensor, dim=0)

				pos_indices = torch.cat([torch.arange(sl, device=device) for sl in span_lens])
				pos_embs = self.sbo_pos_embeddings(pos_indices)

				combined_vecs = torch.cat([left_expanded, right_expanded, pos_embs], dim=1)
				predicted_embeddings = self.sbo_head(combined_vecs)
				sbo_logits = self.lm_head(predicted_embeddings)

		return mlm_logits, sbo_logits

class ChemformerTokenizerFast(PreTrainedTokenizerFast):
	def __init__(self, config_path: str):
		with open(config_path, 'r', encoding='utf-8') as f:
			cfg = json.load(f)

		vocab = {tok: idx for idx, tok in enumerate(cfg['vocabulary'])}
		tokenizer = Tokenizer(
			models.WordLevel(
				vocab=vocab,
				unk_token=cfg['properties']['special_tokens']['unknown']
			)
		)

		tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(cfg['properties']['regex']), behavior="isolated")

		super().__init__(
			tokenizer_object=tokenizer,
			unk_token=   cfg['properties']['special_tokens']['unknown'],
			pad_token=   cfg['properties']['special_tokens']['pad'],
			bos_token=   cfg['properties']['special_tokens']['start'],
			eos_token=   cfg['properties']['special_tokens']['end'],
			mask_token=  cfg['properties']['special_tokens']['mask'],
			sep_token=   cfg['properties']['special_tokens']['sep'],
			additional_special_tokens=[]
		)

		self.chem_start_idx = cfg['properties']['chem_start_idx']

	def convert_tokens_to_string(self, tokens: List[str]) -> str:
		return "".join(tokens)

	def decode(
		self,
		token_ids: Union[List[int], torch.Tensor],
		skip_special_tokens: bool = False,
		**kwargs
	) -> str:
		toks = super().convert_ids_to_tokens(token_ids, skip_special_tokens=skip_special_tokens)

		return self.convert_tokens_to_string(toks)

	def batch_decode(
		self,
		token_ids_list: Union[List[List[int]], torch.Tensor],
		skip_special_tokens: bool = False,
		**kwargs
	) -> List[str]:
		if isinstance(token_ids_list, torch.Tensor):
			token_ids_list = token_ids_list.tolist()

		decoded: List[str] = []
		for ids in token_ids_list:
			toks = self.convert_ids_to_tokens(
				ids,
				skip_special_tokens=skip_special_tokens
			)
			decoded.append(self.convert_tokens_to_string(toks))

		return decoded

class PubChemDataset(Dataset):
	def __init__(self, file_path, tokenizer, max_length=512):
		self.tokenizer = tokenizer
		self.max_length = max_length
		self.smiles_list = []
		print(f"Attempting to load dataset from: {file_path}")
		try:
			with open(file_path, 'r', encoding='utf-8') as f:
				self.smiles_list = [line.strip() for line in f if line.strip()]
		except FileNotFoundError:
			print(f"Warning: Dataset file not found. Using dummy data.")
			# Create some dummy SMILES data for testing
			self.smiles_list = [
				"CCO",
				"CC(=O)O",
				"c1ccccc1",
				"CCN(CC)CC",
				"CC(C)C"
			] * 20  # Repeat to have some data

		if self.smiles_list:
			print(f"Dataset loaded with {len(self.smiles_list)} samples.")

		self.mask_prob = 0.15
		self.geom_p = 0.2
		self.max_span_len = 10

	def __len__(self):
		return len(self.smiles_list)

	def __getitem__(self, idx):
		smiles = self.smiles_list[idx]
		tokenized = self.tokenizer(smiles, add_special_tokens=False, padding=False, truncation=False)
		input_ids = tokenized['input_ids']

		masked_input_ids, labels, span_boundaries = self._create_masked_lm_predictions(input_ids)

		final_input_ids = [self.tokenizer.bos_token_id] + masked_input_ids + [self.tokenizer.eos_token_id]
		final_labels = [-100] + labels + [-100]

		adjusted_span_boundaries = []
		sbo_labels = []

		for start, end, length in span_boundaries:
			# Adjust for BOS token and validate bounds
			adj_start = start + 1
			adj_end = end + 1

			# Ensure adjusted indices are within the padded sequence bounds
			if adj_end < self.max_length:
				adjusted_span_boundaries.append((adj_start, adj_end, length))

				span_true_tokens = input_ids[start : start + length]
				sbo_labels.extend(span_true_tokens)

		padding_length = self.max_length - len(final_input_ids)
		if padding_length > 0:
			final_input_ids.extend([self.tokenizer.pad_token_id] * padding_length)
			final_labels.extend([-100] * padding_length)
		else:
			final_input_ids = final_input_ids[:self.max_length]
			final_labels = final_labels[:self.max_length]

		return {
			"input_ids": torch.tensor(final_input_ids, dtype=torch.long),
			"labels": torch.tensor(final_labels, dtype=torch.long),
			"sbo_labels": torch.tensor(sbo_labels, dtype=torch.long),
			"span_boundaries": adjusted_span_boundaries
		}

	def _create_masked_lm_predictions(self, tokens):
		n_tokens = len(tokens)
		if n_tokens < 3:
			 return tokens, [-100] * n_tokens, []

		masked_lm_labels = [-100] * n_tokens
		span_boundaries_for_sbo = []

		n_to_mask = int(math.ceil(n_tokens * self.mask_prob))
		masked_indices = np.zeros(n_tokens, dtype=bool)

		num_masked = 0
		attempts = 0
		while num_masked < n_to_mask and attempts < 1000:
			attempts += 1
			span_len = min(np.random.geometric(p=self.geom_p), self.max_span_len)

			# Ensure we have enough tokens for boundary indices
			if span_len <= 0 or span_len >= n_tokens - 1:
				continue

			# Make sure we can fit the span with valid boundary indices
			max_start = n_tokens - span_len - 1
			if max_start <= 0:
				continue

			start_index = np.random.randint(0, max_start)
			end_index = start_index + span_len - 1

			# Check if we would exceed masking limit or overlap with existing masks
			if num_masked + span_len > n_to_mask or np.any(masked_indices[start_index : start_index + span_len]):
				continue

			for i in range(span_len):
				idx = start_index + i
				masked_indices[idx] = True
				masked_lm_labels[idx] = tokens[idx]

			num_masked += span_len

			left_boundary = max(0, start_index - 1) if start_index > 0 else start_index
			right_boundary = min(end_index + 1, n_tokens - 1) if end_index + 1 < n_tokens else end_index

			span_boundaries_for_sbo.append((left_boundary, right_boundary, span_len))

		masked_tokens = list(tokens)
		for i, is_masked in enumerate(masked_indices):
			if is_masked:
				if np.random.rand() < 0.8:
					masked_tokens[i] = self.tokenizer.mask_token_id
				elif np.random.rand() < 0.5:
					masked_tokens[i] = np.random.randint(0, self.tokenizer.vocab_size)

		return masked_tokens, masked_lm_labels, span_boundaries_for_sbo

def collate_fn(batch):
	input_ids = torch.stack([item['input_ids'] for item in batch])
	labels = torch.stack([item['labels'] for item in batch])

	sbo_labels_list = [item['sbo_labels'] for item in batch if item['sbo_labels'].numel() > 0]
	if sbo_labels_list:
		sbo_labels = torch.cat(sbo_labels_list)
	else:
		sbo_labels = torch.tensor([], dtype=torch.long)

	span_boundaries = [item['span_boundaries'] for item in batch]

	return {
		"input_ids": input_ids,
		"labels": labels,
		"sbo_labels": sbo_labels,
		"span_boundaries": span_boundaries
	}

def print_model_summary(model):
	print("=" * 80)
	print("MODEL ARCHITECTURE SUMMARY")
	print("=" * 80)
	
	total_params = sum(p.numel() for p in model.parameters())
	trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	
	print(f"Model Type: {model.__class__.__name__}")
	print(f"Total Parameters: {total_params:,}")
	print(f"Trainable Parameters: {trainable_params:,}")
	print(f"Memory footprint (approx): {total_params * 4 / 1024**2:.1f} MB")
	print()
	
	print("LAYER-BY-LAYER BREAKDOWN:")
	for name, module in model.named_modules():
		if len(list(module.children())) == 0:  # Leaf modules only
			params = sum(p.numel() for p in module.parameters())
			if params > 0:
				print(f" - {name:<30}: {params:>8,} parameters")
	
	print("=" * 80)
	print()

class SpanBERT_Trainer:
	def __init__(self, model, train_loader, val_loader, optimizer, scheduler, device, config):
		self.model = model.to(device)
		self.train_loader = train_loader
		self.val_loader = val_loader
		self.optimizer = optimizer
		self.scheduler = scheduler
		self.device = device
		self.config = config
		self.writer = SummaryWriter(log_dir=config.log_dir)
		self.criterion = nn.CrossEntropyLoss(ignore_index=-100)

		self.epoch = 0
		self.global_step = 0

		self._load_checkpoint()

	def _save_checkpoint(self):
		"""Saves model and trainer state to separate files."""
		if not os.path.exists(self.config.save_dir):
			os.makedirs(self.config.save_dir)

		model_path = os.path.join(self.config.save_dir, "model_latest.pt")
		torch.save(self.model.state_dict(), model_path)

		trainer_state = {
			'epoch': self.epoch,
			'global_step': self.global_step,
			'optimizer_state_dict': self.optimizer.state_dict(),
			'scheduler_state_dict': self.scheduler.state_dict(),
		}
		trainer_path = os.path.join(self.config.save_dir, "trainer_latest.pt")
		torch.save(trainer_state, trainer_path)

		print(f"Checkpoint saved at epoch {self.epoch}, global step {self.global_step}")

	def _load_checkpoint(self):
		model_path = os.path.join(self.config.save_dir, "model_latest.pt")
		trainer_path = os.path.join(self.config.save_dir, "trainer_latest.pt")

		if os.path.exists(model_path) and os.path.exists(trainer_path):
			print("Resuming training from the latest checkpoint...")

			self.model.load_state_dict(torch.load(model_path, map_location=self.device))

			trainer_state = torch.load(trainer_path, map_location=self.device)
			self.optimizer.load_state_dict(trainer_state['optimizer_state_dict'])
			self.scheduler.load_state_dict(trainer_state['scheduler_state_dict'])
			self.epoch = trainer_state['epoch']
			self.global_step = trainer_state['global_step']

			print(f"Resumed from Epoch {self.epoch}, Global Step {self.global_step}")
		else:
			print("No checkpoint found. Starting training from scratch.")

	def _train_epoch(self):
		self.model.train()
		epoch_loss = 0
		pbar = tqdm(self.train_loader, desc=f"Training Epoch {self.epoch+1}", leave=False, initial=0)

		for batch in pbar:
			self.optimizer.zero_grad()

			input_ids = batch['input_ids'].to(self.device)
			mlm_labels = batch['labels'].to(self.device)
			sbo_labels = batch['sbo_labels'].to(self.device) if batch['sbo_labels'].numel() > 0 else None
			span_boundaries = batch['span_boundaries']

			mlm_logits, sbo_logits = self.model(input_ids, span_boundaries, sbo_labels)

			loss, loss_mlm, loss_sbo = self._compute_loss(mlm_logits, sbo_logits, mlm_labels, sbo_labels)

			if not torch.isnan(loss) and not torch.isinf(loss):
				loss.backward()
				torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
				self.optimizer.step()
				self.scheduler.step()

				epoch_loss += loss.item()
				self.writer.add_scalar("Loss/train_step", loss.item(), self.global_step)
				self.writer.add_scalar("Loss/train_mlm", loss_mlm.item(), self.global_step)
				if loss_sbo.item() > 0:
					self.writer.add_scalar("Loss/train_sbo", loss_sbo.item(), self.global_step)
				self.writer.add_scalar("LR", self.scheduler.get_last_lr()[0], self.global_step)

			self.global_step += 1
			pbar.set_postfix(
				loss=f"{loss.item():.4f}", 
				mlm=f"{loss_mlm.item():.4f}",
				sbo=f"{loss_sbo.item():.4f}" if loss_sbo.item() > 0 else "0.0000",
				lr=f"{self.scheduler.get_last_lr()[0]:.2e}"
			)

		return epoch_loss / len(self.train_loader)

	def _validate_epoch(self):
		self.model.eval()
		epoch_loss = 0
		epoch_mlm_loss = 0
		epoch_sbo_loss = 0
		num_batches = 0
		
		pbar = tqdm(self.val_loader, desc=f"Validating Epoch {self.epoch+1}", leave=False)

		with torch.no_grad():
			for batch in pbar:
				input_ids = batch['input_ids'].to(self.device)
				mlm_labels = batch['labels'].to(self.device)
				sbo_labels = batch['sbo_labels'].to(self.device) if batch['sbo_labels'].numel() > 0 else None
				span_boundaries = batch['span_boundaries']

				mlm_logits, sbo_logits = self.model(input_ids, span_boundaries, sbo_labels)
				loss, loss_mlm, loss_sbo = self._compute_loss(mlm_logits, sbo_logits, mlm_labels, sbo_labels)

				if not torch.isnan(loss) and not torch.isinf(loss):
					epoch_loss += loss.item()
					epoch_mlm_loss += loss_mlm.item()
					epoch_sbo_loss += loss_sbo.item()
					num_batches += 1

		if num_batches > 0:
			avg_loss = epoch_loss / num_batches
			avg_mlm_loss = epoch_mlm_loss / num_batches
			avg_sbo_loss = epoch_sbo_loss / num_batches
			
			self.writer.add_scalar("Loss/val_epoch", avg_loss, self.global_step)
			self.writer.add_scalar("Loss/val_mlm", avg_mlm_loss, self.global_step)
			self.writer.add_scalar("Loss/val_sbo", avg_sbo_loss, self.global_step)
			
			return avg_loss
		else:
			return float('inf')

	def _compute_loss(self, mlm_logits, sbo_logits, mlm_labels, sbo_labels):
		# Masked Language Model loss
		loss_mlm = self.criterion(mlm_logits.view(-1, self.config.vocab_size), mlm_labels.view(-1))
		
		# Span Boundary Objective loss
		loss_sbo = torch.tensor(0.0, device=self.device)
		if sbo_logits is not None and sbo_labels is not None and sbo_labels.numel() > 0:
			loss_sbo = self.criterion(sbo_logits.view(-1, self.config.vocab_size), sbo_labels.view(-1))

		total_loss = loss_mlm + loss_sbo
		return total_loss, loss_mlm, loss_sbo

	def train(self, num_epochs):
		print(f"Starting training for {num_epochs} epochs...")
		best_val_loss = float('inf')
		
		for epoch_num in range(self.epoch, num_epochs):
			self.epoch = epoch_num
			train_loss = self._train_epoch()
			val_loss = self._validate_epoch()

			print(f"Epoch {self.epoch}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

			self._save_checkpoint()
			
			if val_loss < best_val_loss:
				best_val_loss = val_loss
				best_model_path = os.path.join(self.config.save_dir, "model_best.pt")
				torch.save(self.model.state_dict(), best_model_path)
				print(f"New best model saved with validation loss: {val_loss:.4f}")

		self.writer.close()
		print("Training finished.")

PATH = "."

config = SimpleNamespace(
	d_model=512,
	depth=6,
	n_heads=8,
	n_kv_heads=8,
	max_seq_len=512,
	dropout=0.1,
	is_causal=False,
	rope=ComplexFoPE,
	norm=RMSNorm,

	sbo_pos_emb_dim=128,
	max_span_len=10,

	batch_size=128,
	num_epochs=3,
	learning_rate=1e-4,

	log_dir=f"{PATH}/runs/spanbert_pubchem",
	save_dir=f"{PATH}/checkpoints/spanbert_pubchem",

	tokenizer_file=f"{PATH}/small_vocab.json",
	dataset_path=f"{PATH}/pubchem-10m.txt"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

try:
	tokenizer = ChemformerTokenizerFast(config.tokenizer_file)
	config.vocab_size = tokenizer.vocab_size
	print(f"Loaded tokenizer with vocab size: {config.vocab_size}")
except Exception as e:
	print(f"Error loading tokenizer: {e}")

ds = PubChemDataset(file_path=config.dataset_path, tokenizer=tokenizer, max_length=config.max_seq_len)
train_size = int(0.9 * len(ds))
val_size = len(ds) - train_size
train_ds, val_ds = random_split(ds, [train_size, val_size])
train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn)
val_dl = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)

print(f"Train dataset size: {len(train_ds)}")
print(f"Validation dataset size: {len(val_ds)}")

model = SmilesTransformer(config)
print_model_summary(model)

main_params = []
no_decay = []
for name, p in model.named_parameters():
	if p.requires_grad:
		if "bias" in name or "norm" in name.lower() or "layer_scale" in name:
			no_decay.append(p)
		else:
			main_params.append(p)

print(f"Found {len(main_params)} parameter tensors with weight decay and {len(no_decay)} without.")

optimizer = optim.AdamW([
	{"params": main_params, "weight_decay": 0.1},
	{"params": no_decay, "weight_decay": 0.0},
], lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8)

total_steps = len(train_dl) * config.num_epochs

scheduler = get_cosine_schedule_with_warmup(
	optimizer,
	num_warmup_steps=min(1000, total_steps // 10),
	num_training_steps=total_steps
)

trainer = SpanBERT_Trainer(model, train_dl, val_dl, optimizer, scheduler, device, config)
trainer.train(config.num_epochs)
