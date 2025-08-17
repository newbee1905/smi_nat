import gc
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math

from dion import Muon

import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import time
from types import SimpleNamespace

from typing import Optional, Tuple

from torch.utils.data import Dataset, DataLoader, random_split

from norm import RMSNorm
from positional_encoding import ComplexRoPE, ComplexFoPE
from tokenizer import ChemformerTokenizerFast
from transformer import SMI_NAT
from hrm import HRM
from trainer import Trainer

from lion_pytorch import Lion
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

print(f"PyTorch version: {torch.__version__}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
  print(f"Device name: {torch.cuda.get_device_name(device)}")

config = SimpleNamespace(
	batch_size=4,
	max_seq_len=128,
	n_heads=8,
	n_kv_heads=8,
	dropout=0.1, 
	is_causal=False,
	depth=4,
	d_model=512,
	rope=ComplexFoPE,
	norm=RMSNorm,
	n_cycles=2,
	t_steps=2,
	d_latent=128,
	# vocab_size will be set after loading tokenizer
)

class ReactionDataset(Dataset):
	def __init__(self, data, tokenizer, max_len):
		self.data = data
		self.tokenizer = tokenizer
		self.max_len = max_len
		self.mfpgen = Chem.rdFingerprintGenerator.GetMorganGenerator(radius=8, fpSize=4096)

		self.pad_token_id = tokenizer.pad_token_id
		self.mask_token_id = tokenizer.mask_token_id
		self.bos_token = tokenizer.bos_token
		self.eos_token = tokenizer.eos_token

	def __len__(self):
		return len(self.data)

	def __getitem__(self, idx):
		reaction_str = self.data[idx]
		try:
			reactants_smi, products_smi = reaction_str.split('>>')
			reactants_smi = reactants_smi.strip()
			products_smi = products_smi.strip()

			reactants_mol = Chem.MolFromSmiles(reactants_smi)
			products_mol = Chem.MolFromSmiles(products_smi)

			reactants_smi = Chem.MolToSmiles(reactants_mol, canonical=True)
			products_smi = Chem.MolToSmiles(products_mol, canonical=True)

			reactants_fp = self.mfpgen.GetFingerprint(reactants_mol)
			products_fp = self.mfpgen.GetFingerprint(products_mol)

			tanimoto_sim = DataStructs.TanimotoSimilarity(reactants_fp, products_fp)
		except ValueError:
			print(f"Warning: Skipping malformed reaction string: {reaction_str}")
			return self.__getitem__(0)

		input_encoding = self.tokenizer(
			reactants_smi, 
			truncation=True, 
			max_length=self.max_len, 
			padding='max_length', 
			return_tensors='pt',
		)
		input_ids = input_encoding['input_ids'].squeeze(0)

		labels = self.tokenizer.encode(
			products_smi + self.eos_token,
			add_special_tokens=True,
			truncation=True, 
			max_length=self.max_len,
		)
		
		label_padding_len = self.max_len - len(labels)
		labels.extend([0] * label_padding_len)

		return input_ids, torch.tensor(labels, dtype=torch.long), torch.tensor(tanimoto_sim, dtype=torch.float)

if __name__ == '__main__':
	torch.manual_seed(0)
	tokenizer = ChemformerTokenizerFast(config_path='small_vocab.json')
	config.vocab_size = tokenizer.vocab_size

	df = pd.read_csv("USPTO_50K.csv")
	# df = df.sample(frac=0.05, random_state=0)
	reaction_list = df['reactions'].tolist()
	dataset = ReactionDataset(reaction_list, tokenizer, config.max_seq_len)

	# Split dataset
	train_size = int(0.8 * len(dataset))
	val_size = int(0.1 * len(dataset))
	test_size = len(dataset) - train_size - val_size
	train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

	train_dl = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
	val_dl = DataLoader(val_dataset, batch_size=config.batch_size)
	test_dl = DataLoader(test_dataset, batch_size=config.batch_size)
	
	# model = SMI_NAT(config).to(device)
	model = HRM(config).to(device)

	main_params = []
	no_decay = []

	for name, p in model.named_parameters():
		if "bias" in name or "norm" in name:
			no_decay.append(p)
		else:
			main_params.append(p)

	# model = torch.compile(model, mode="max-autotune")

	optimizer = optim.AdamW([
		{"params": main_params, "lr": 5e-3, "weight_decay": 0.1},
		{"params": no_decay, "lr": 5e-3, "weight_decay": 0.0},
	], betas=(0.9, 0.999))

	training_steps = len(train_dl)
	total_steps = training_steps * 25

	scheduler = get_cosine_schedule_with_warmup(
		optimizer,
		num_warmup_steps=int(total_steps * 0.01),
		num_training_steps=total_steps
	)

	trainer = Trainer(model, optimizer, train_dl, val_dl, tokenizer, scheduler=scheduler, device=device)
	try:
		trainer.train(epochs=100)
	except KeyboardInterrupt:
		pass
	finally:
		trainer.test(test_dl)

