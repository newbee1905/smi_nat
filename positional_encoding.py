import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

class RoPE(nn.Module):
	def __init__(self, d_head: int, max_seq_len: int = 4096, theta: float = 10000.0):
		super().__init__()
		self.d_head = d_head
		self.d_half = d_head // 2
		self.theta = theta

		inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
		self.register_buffer("inv_freq", inv_freq, persistent=False)

		self._cached_seq_len = 0
		self.register_buffer("cos_cached", None, persistent=False)
		self.register_buffer("sin_cached", None, persistent=False)

		if max_seq_len > 0:
			self._update_cache(max(max_seq_len, 16), self.inv_freq.device)

	@torch.compiler.disable
	def _update_cache(self, seq_len: int, device: torch.device):
		if seq_len <= self._cached_seq_len:
			return

		new_seq_len = int(max(seq_len, math.ceil(seq_len * 1.25), max(1, self._cached_seq_len * 2)))
		t = torch.arange(new_seq_len, device=device, dtype=torch.float32)

		freqs = torch.outer(t, self.inv_freq)
		emb = torch.cat((freqs, freqs), dim=-1)

		self.cos_cached = emb.cos().to(device)
		self.sin_cached = emb.sin().to(device)
		self._cached_seq_len = new_seq_len

	def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
		"""Rotates half the hidden dimensions of the input tensor."""
		# x1 = x[..., : self.d_head // 2]
		# x2 = x[..., self.d_head // 2 :]
		x1, x2 = x.chunk(2, dim=-1)

		return torch.cat((-x2, x1), dim=-1)

	def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> torch.Tensor:
		if seq_len is None:
			seq_len = x.shape[1]

		if seq_len > self._cached_seq_len:
			self._update_cache(seq_len, self.inv_freq.device)

		input_dtype = x.dtype
		x = x.to(torch.float32)

		cos = self.cos_cached[:seq_len]
		sin = self.sin_cached[:seq_len]

		cos = cos.view(1, seq_len, 1, self.d_head)
		sin = sin.view(1, seq_len, 1, self.d_head)

		rotated_x = (x * cos) + (self._rotate_half(x) * sin)

		return rotated_x.to(input_dtype)

class FoPE(RoPE):
	def __init__(
		self, d_head: int, max_seq_len: int = 4096, theta: float = 10000.0,
		d_fourier: int = 16, fourier_variance: float = 0.3,
	):
		super().__init__(d_head, max_seq_len=0, theta=theta)

		self.d_fourier = d_fourier
		self.fourier_variance = fourier_variance

		# Calculate floor frequency: components below this are undertrained
		floor_freq = (2 * math.pi) / max_seq_len
		base_inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))

		# Frequencies are the inverse of theta
		base_freqs_val = 1.0 / base_inv_freq

		# Clip undertrained frequencies to zero
		base_inv_freq[base_freqs_val < floor_freq] = 0

		fourier_coef = torch.randn(d_head // 2, d_fourier, dtype=torch.float32) * fourier_variance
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

		base_inv_freq = self.inv_freq.to(torch.float32)
		fourier_coef = self.fourier_coef.to(torch.float32)
		harmonic_inv_freq = self.harmonic_inv_freq.to(torch.float32)

		# Calculate floor frequency: components below this are undertrained
		floor_freq = (2 * math.pi) / seq_len
		base_freqs_val = 1.0 / self.inv_freq

		# Clip undertrained frequencies to zero
		self.inv_freq[base_freqs_val < floor_freq] = 0

		t = torch.arange(seq_len, device=device, dtype=torch.float32)

		# Base rotational components (from clipped frequencies)
		base_freqs = torch.outer(t, self.inv_freq)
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

		# Concatenate to full dimension and store in cache
		emb_cos = torch.cat((final_cos, final_cos), dim=-1)
		emb_sin = torch.cat((final_sin, final_sin), dim=-1)

		self.cos_cached = emb_cos.to(device)
		self.sin_cached = emb_sin.to(device)
		self._cached_seq_len = new_seq_len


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
		self.inv_freq[base_freqs_val < floor_freq] = 0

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
