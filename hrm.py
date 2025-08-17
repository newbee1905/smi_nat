import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer import Block
from dataclasses import dataclass

@dataclass
class HierarchicalReasoningModel_ACTV1InnerCarry:
	z_H: torch.Tensor
	z_L: torch.Tensor

class H_Module(nn.Module):
	def __init__(self, config):
		super().__init__()

		self.blocks = nn.Sequential(*[Block(config) for _ in range(config.depth)])

	def forward(self, z_h_prev, z_l_final):
		combined_input = z_h_prev + z_l_final

		return self.blocks(combined_input)

class L_Module(nn.Module):
	def __init__(self, config):
		super().__init__()

		self.blocks = nn.Sequential(*[Block(config) for _ in range(config.depth)])

	def forward(self, z_l_prev, z_h_current, x_input_embedding):
		combined_input = z_l_prev + z_h_current + x_input_embedding
		# combined_input = z_l_prev + z_h_current
		
		return self.blocks(combined_input)

class Autoencoder(nn.Module):
	def __init__(self, d_input, d_latent, d_hidden_mul=2):
		super().__init__()
		d_hidden = d_input * d_hidden_mul

		self.enc_in = nn.Linear(d_input, d_hidden * 2, bias=False)
		self.enc_out = nn.Linear(d_hidden, d_latent)
		
		self.dec_in = nn.Linear(d_latent, d_hidden * 2, bias=False)
		self.dec_out = nn.Linear(d_hidden, d_input, bias=False)

		self.attention_net = nn.Sequential(
			nn.Linear(d_latent, d_latent // 2),
			nn.SiLU(),
			nn.Linear(d_latent // 2, 1)
		)

	def encode(self, x):
		h, gate = self.enc_in(x).chunk(2, dim=-1)
		h = F.silu(h) * gate
		return self.enc_out(h)

	def decode(self, z):
		h, gate = self.dec_in(z).chunk(2, dim=-1)
		h = F.silu(h) * gate
		return self.dec_out(h)

	def forward(self, x):
		z = self.encode(x)
		reconstructed_x = self.decode(z)

		attn_scores = self.attention_net(z)
		attn_weights = F.softmax(attn_scores, dim=1)
		pooled_z = torch.sum(z * attn_weights, dim=1)

		return reconstructed_x, z, pooled_z

class HRM(nn.Module):
	def __init__(self, config):
		super().__init__()
		self.config = config
		self.d_model = config.d_model
		self.d_head = self.d_model // config.n_heads
		self.n_cycles = config.n_cycles
		self.t_steps = config.t_steps
		self.max_seq_len = config.max_seq_len

		config.rope_obj = config.rope(self.d_head, config.max_seq_len)

		self.emb = nn.Embedding(config.vocab_size, self.d_model)
		self.lm_head = nn.Linear(self.d_model, config.vocab_size, bias=False)

		self.h_module = H_Module(config)
		self.l_module = L_Module(config)
		self.autoencoder = Autoencoder(self.d_model, config.d_latent)

	def forward(self, x_input):
		bsz = x_input.shape[0]
		z_h = torch.zeros(bsz, self.max_seq_len, self.d_model, device=x_input.device)
		x_embedded = self.emb(x_input)
		z_l = torch.zeros(bsz, self.max_seq_len, self.d_model, device=x_input.device)
		# z_l = x_embedded
		
		# latent_vectors = []
		# reconstruction_pairs = []

		# for _ in range(self.n_cycles):
		# 	for i in range(self.t_steps):
		# 		z_l = self.l_module(z_l, z_h, x_embedded)
			
		# 	original_l = z_l

		# 	if self.training:
		# 		reconstructed_l, z, pooled_z = self.autoencoder(original_l)
			
		# 		latent_vectors.append(pooled_z)
		# 		reconstruction_pairs.append((original_l, reconstructed_l))
			
		# 		z_h = self.h_module(z_h, reconstructed_l)

		# 	else:
		# 		z_h = self.h_module(z_h, z_l)

		# 	if not self.training:
		# 		z_h = z_h.detach()
		# 		z_l = z_l.detach()
			
		# original_l = z_l
		# # get the state of supposedlly correct product
		# if self.training:
		# 	for i in range(self.t_steps):
		# 		if i == 0:
		# 			z_l = z_l + x_embedded
		# 		z_l = self.l_module(z_l, z_h, x_embedded)

		# 	reconstructed_l, z, pooled_z = self.autoencoder(original_l)
		
		# 	latent_vectors.append(pooled_z)
		# 	reconstruction_pairs.append((original_l, reconstructed_l))

		# 	z_h = z_h.detach()
		# 	z_l = z_l.detach()
		
		# logits = self.lm_head(z_h)

		# return logits, latent_vectors, reconstruction_pairs
		
		with torch.no_grad():
			for h_step in range(self.n_cycles):
				for l_step in range(self.t_steps):
					if not h_step == self.n_cycles - 1 and l_step == self.t_steps - 1:
						z_l = self.l_module(z_l, z_h, x_embedded)

				if not h_step == self.n_cycles - 1:
					z_h = self.h_module(z_h, z_l)
		assert not z_h.requires_grad and not z_l.requires_grad

		z_l = self.l_module(z_l, z_h, x_embedded)
		z_h = self.h_module(z_h, z_l)

		logits = self.lm_head(z_h)

		return logits

class HRMLoss(nn.Module):
	def __init__(self, lambdas):
		super().__init__()
		self.lambdas = lambdas
		self.prediction_loss_fn = nn.CrossEntropyLoss(ignore_index=0)
		self.recon_loss_fn = nn.MSELoss()

	def forward(self, model_outputs, targets, mode='linear_interpolation', reaction_coords=None):
		logits, latent_vectors, reconstruction_pairs = model_outputs
		y_target, smiles_data = targets

		loss_pred = self.prediction_loss_fn(y_prediction, y_target)
		
		loss_recon = 0.0
		for original, reconstructed in reconstruction_pairs:
			loss_recon += self.recon_loss_fn(reconstructed, original)
		loss_recon /= len(reconstruction_pairs)

		# Terminal latent space loss
		z_initial = latent_vectors[0]
		z_final = latent_vectors[-1]
		reactants, products = smiles_data
		target_tanimoto = calculate_tanimoto_similarity(reactants, products).to(y_prediction.device)
		cosine_dist_terminal = 1 - F.cosine_similarity(z_initial, z_final)
		loss_term = F.mse_loss(cosine_dist_terminal, target_tanimoto)
		
		# Intermediate loss (mode-dependent)
		loss_inter = 0.0
		n_cycles = len(latent_vectors)
		if n_cycles > 2:
			if mode == 'linear_interpolation':
				for i in range(1, n_cycles - 1):
					z_i = latent_vectors[i]
					step_fraction = (i + 1) / n_cycles
					target_dist = step_fraction * target_tanimoto
					cosine_dist_inter = 1 - F.cosine_similarity(z_initial, z_i)
					loss_inter += F.mse_loss(cosine_dist_inter, target_dist)
				loss_inter /= (n_cycles - 2)
			
			elif mode == 'reaction_coordinate':
				if reaction_coords is None:
					raise ValueError("reaction_coords must be provided for 'reaction_coordinate' mode.")
				scaling_constant = 5.0
				for i in range(1, n_cycles - 1):
					z_i = latent_vectors[i]
					rc_target = reaction_coords[:, i-1] * scaling_constant
					l2_distance = torch.norm(z_i - z_initial, p=2, dim=1)
					loss_inter += F.mse_loss(l2_distance, rc_target.to(y_prediction.device))
				loss_inter /= (n_cycles - 2)
			else:
				raise ValueError(f"Unknown mode: {mode}")

		total_loss = (
			self.lambdas['pred'] * loss_pred + 
			self.lambdas['term'] * loss_term + 
			self.lambdas['inter'] * loss_inter +
			self.lambdas['recon'] * loss_recon
		)

		return total_loss
