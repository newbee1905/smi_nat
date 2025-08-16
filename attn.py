import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange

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

		# self.rope = config.rope(self.d_head, config.max_seq_len)
		self.rope = config.rope_obj

	def forward(self, query: torch.Tensor, mask: torch.Tensor = None, rope = True) -> torch.Tensor:
		bsz, seq_len, _ = query.shape

		k = self.k_proj(query)
		q = self.q_proj(query)
		v = self.v_proj(query)

		# q = rearrange(q, 'b s (h d) -> b s h d', d=self.d_head)
		# k = rearrange(k, 'b s (h d) -> b s h d', d=self.d_head)
		# v = rearrange(v, 'b s (h d) -> b s h d', d=self.d_head)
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

		# output = rearrange(output, 'b h s d -> b s (h d)')
		output = output.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

		output = self.proj(output)
		output = self.res_dropout(output)

		return output
