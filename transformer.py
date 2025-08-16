import torch
import torch.nn as nn
import torch.nn.functional as F

from attn import Attention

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
		self.ln1 = config.norm(config.d_model)
		self.attn = Attention(config)
		self.layer_scale1 = nn.Parameter(torch.ones(config.d_model) * 1e-4)
		self.ln2 = config.norm(config.d_model)
		self.layer_scale2 = nn.Parameter(torch.ones(config.d_model) * 1e-4)
		self.mlp = MLP(config)

	def forward(self, x):
		x = x + self.attn(self.ln1(x)) * self.layer_scale1
		x = x + self.mlp(self.ln2(x)) * self.layer_scale2
		return x

class SMI_NAT(nn.Module):
	def __init__(self, config):
		super().__init__()

		self.d_head = config.d_model // config.n_heads

		config.rope_obj = config.rope(self.d_head, config.max_seq_len)
		self.config = config

		self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
		self.dropout = nn.Dropout(config.dropout)
		self.blocks = nn.ModuleList([Block(config) for _ in range(config.depth)])
		self.ln_final = nn.LayerNorm(config.d_model)
		self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

		# Weight tying
		self.token_embedding.weight = self.lm_head.weight

	def forward(self, idx):
		bsz, seq_len = idx.size()
		emb = self.token_embedding(idx)
		x = self.dropout(emb)

		for block in self.blocks:
			x = block(x)

		x = self.ln_final(x)
		logits = self.lm_head(x)
		return logits
