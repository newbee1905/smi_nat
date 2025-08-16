import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math

import triton
import triton.language as tl

import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import time
from types import SimpleNamespace

from typing import Optional, Tuple

from torch.utils.data import Dataset, DataLoader

from norm import RMSNorm
from positional_encoding import ComplexFoPE
from tokenizer import ChemformerTokenizerFast
from transformer import SMI_NAT

print(f"PyTorch version: {torch.__version__}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
  print(f"Device name: {torch.cuda.get_device_name(device)}")

base_config = SimpleNamespace(
	batch_size=4,
	max_seq_len=512,
	n_heads=8,
	n_kv_heads=8,
	dropout=0.1, 
	is_causal=False,
	depth=6,
	d_model=512,
	rope=ComplexFoPE,
	norm=RMSNorm,
	# vocab_size will be set after loading tokenizer
)

class ReactionDataset(Dataset):
	def __init__(self, data, tokenizer, max_len):
		self.data = data
		self.tokenizer = tokenizer
		self.max_len = max_len

	def __len__(self):
		return len(self.data)

	def __getitem__(self, idx):
		reaction_str = self.data[idx]
		try:
			reactants, products = reaction_str.split('>>')
		except ValueError:
			print(f"Warning: Skipping malformed reaction string: {reaction_str}")
			return self.__getitem__(0)

		input_encoding = self.tokenizer(
			reactants.strip(), 
			truncation=True, 
			max_length=self.max_len, 
			padding='max_length', 
			return_tensors='pt'
		)
		input_ids = input_encoding['input_ids'].squeeze(0) # Remove batch dimension

		labels = self.tokenizer.encode(
			products.strip(), 
			add_special_tokens=False, # We don't need special tokens within the label sequence
			truncation=True, 
			max_length=self.max_len
		)
		
		label_padding_len = self.max_len - len(labels)
		labels.extend([-100] * label_padding_len)

		return input_ids, torch.tensor(labels, dtype=torch.long)

if __name__ == '__main__':
	tokenizer = ChemformerTokenizerFast(config_path='small_vocab.json')
	base_config.vocab_size = tokenizer.vocab_size

	df = pd.read_csv("USPTO_50K.csv")
	reaction_list = df['reactions'].tolist()
	dataset = ReactionDataset(reaction_list, tokenizer, base_config.max_seq_len)
	dataloader = DataLoader(dataset, batch_size=base_config.batch_size)
	
	model = SMI_NAT(base_config).to(device)
	
	optimizer = optim.AdamW(model.parameters(), lr=1e-4)
	
	model.train()
	print("Starting training...")
	for epoch in range(20): # 10 epochs for demonstration
		total_loss = 0
		for input_ids, labels in tqdm(dataloader, total=len(dataloader)):
			input_ids, labels = input_ids.to(device), labels.to(device)
			
			optimizer.zero_grad()
			
			logits = model(input_ids)
			
			loss = F.cross_entropy(logits.view(-1, base_config.vocab_size), labels.view(-1), ignore_index=-100)
			
			loss.backward()
			optimizer.step()
			
			total_loss += loss.item()
			
		print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader)}")

	print("Training finished.")

