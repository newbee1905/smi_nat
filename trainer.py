import os
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from torch.utils.tensorboard import SummaryWriter

class Trainer:
	def __init__(self, model, optimizer, train_dl, val_dl, tokenizer, scheduler=None, device='cuda', log_dir='runs/smi_nat'):
		self.model = model
		self.optimizer = optimizer
		self.scheduler = scheduler
		self.train_dl = train_dl
		self.val_dl = val_dl
		self.tokenizer = tokenizer
		self.device = device
		self.writer = SummaryWriter(log_dir)
		self.best_val_loss = float('inf')
		self.model_save_path = os.path.join(log_dir, 'best_model.pt')
		self.model.to(self.device)
		self.vocab_size = model.config.vocab_size

	def _train_epoch(self, epoch):
		self.model.train()
		total_loss = 0
		total_loss_pred = 0
		progress_bar = tqdm(self.train_dl, desc=f"Epoch {epoch+1} Training")
		for input_ids, labels, target_tanimoto in progress_bar:
			input_ids, labels, target_tanimoto = input_ids.to(self.device), labels.to(self.device), target_tanimoto.to(self.device)
			
			self.optimizer.zero_grad()
			
			logits = self.model(input_ids)
			
			loss = F.cross_entropy(logits.view(-1, self.vocab_size), labels.view(-1), ignore_index=0)
			
			# logits, latent_vectors, reconstruction_pairs = self.model(input_ids)

			# loss_pred = F.cross_entropy(logits.view(-1, self.vocab_size), labels.view(-1), ignore_index=0)

			# loss_recon = 0.0
			# for original, reconstructed in reconstruction_pairs:
			# 	loss_recon += F.mse_loss(reconstructed, original)
			# loss_recon /= len(reconstruction_pairs)

			# z_initial = latent_vectors[0]
			# z_final = latent_vectors[-1]
			# cosine_dist_terminal = 1 - F.cosine_similarity(z_initial, z_final)
			# loss_term = F.mse_loss(cosine_dist_terminal, target_tanimoto)

			# loss_inter = 0.0
			# n_cycles = len(latent_vectors)
			# if n_cycles > 2:
			# 	for i in range(1, n_cycles - 1):
			# 		z_i = latent_vectors[i]
			# 		step_fraction = (i + 1) / n_cycles
			# 		target_dist = step_fraction * target_tanimoto
			# 		cosine_dist_inter = 1 - F.cosine_similarity(z_initial, z_i)
			# 		loss_inter += F.mse_loss(cosine_dist_inter, target_dist)
			# 	loss_inter /= (n_cycles - 2)
				
			# loss = (loss_pred + loss_recon + loss_term + loss_inter) / 4
			
			loss.backward()
			torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
			self.optimizer.step()
			
			total_loss += loss.item()
			# total_loss_pred += loss_pred.item()
			# progress_bar.set_postfix({'loss': loss.item(), 'loss_pred': loss_pred.item()})
			progress_bar.set_postfix({'loss': loss.item()})
			
		avg_loss = total_loss / len(self.train_dl)
		# avg_loss_pred = total_loss_pred / len(self.train_dl)
		# self.writer.add_scalar('Loss/total', avg_loss, epoch)
		# self.writer.add_scalar('Loss/train', avg_loss_pred, epoch)
		self.writer.add_scalar('Loss/train', avg_loss, epoch)
		return avg_loss

	def _validate_epoch(self, epoch):
		self.model.eval()
		total_loss = 0
		progress_bar = tqdm(self.val_dl, desc=f"Epoch {epoch+1} Validation")
		with torch.no_grad():
			printed_examples = False
			for input_ids, labels, target_tanimoto in progress_bar:
				# input_ids, labels = input_ids.to(self.device), labels.to(self.device)
				input_ids, labels, target_tanimoto = input_ids.to(self.device), labels.to(self.device), target_tanimoto.to(self.device)
				
				logits = self.model(input_ids)
				# logits, latent_vectors, reconstruction_pairs = self.model(input_ids)

				loss = F.cross_entropy(logits.view(-1, self.vocab_size), labels.view(-1), ignore_index=0)

				total_loss += loss.item()
				progress_bar.set_postfix({'val_loss': loss.item()})

				if not printed_examples:
					predicted_ids = torch.argmax(logits, dim=-1)

					input_ids_cpu = input_ids.cpu()
					labels_cpu = labels.cpu()
					predicted_ids_cpu = predicted_ids.cpu()
					
					print("\n--- Decoded Test Examples (First Batch) ---")
					for i in range(input_ids_cpu.shape[0]):
						decoded_input = self.tokenizer.decode(input_ids_cpu[i], skip_special_tokens=True)
						
						true_label_ids = labels_cpu[i][labels_cpu[i] != 0]
						decoded_label = self.tokenizer.decode(true_label_ids, skip_special_tokens=True)

						pred_ids_for_decode = predicted_ids_cpu[i][:len(true_label_ids)]
						decoded_prediction = self.tokenizer.decode(pred_ids_for_decode, skip_special_tokens=True)
						
						print(f"\nExample {i+1}:")
						print(f"  Input	  (Reactants): {decoded_input}")
						print(f"  True Label (Products): {decoded_label}")
						print(f"  Prediction (Products): {decoded_prediction}")
					
					print("------------------------------------------")
					printed_examples = True
		
		avg_loss = total_loss / len(self.val_dl)
		self.writer.add_scalar('Loss/validation', avg_loss, epoch)
		
		if avg_loss < self.best_val_loss:
			self.best_val_loss = avg_loss
			torch.save(self.model.state_dict(), self.model_save_path)
			print(f"New best model saved with val_loss: {self.best_val_loss:.4f}")

		return avg_loss

	def train(self, epochs):
		print("Starting training...")
		for epoch in range(epochs):
			train_loss = self._train_epoch(epoch)
			val_loss = self._validate_epoch(epoch)
			
			if self.scheduler:
				self.scheduler.step()
				self.writer.add_scalar('LR', self.scheduler.get_last_lr()[0], epoch)

			print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
		
		self.writer.close()
		print("Training finished.")
		print(f"Best model saved at {self.model_save_path} with validation loss {self.best_val_loss:.4f}")

	def test(self, test_dl):
		print("\nTesting with best model...")
		self.model.load_state_dict(torch.load(self.model_save_path))
		self.model.eval()
		total_loss = 0
		progress_bar = tqdm(test_dl, desc="Testing")
		with torch.no_grad():
			printed_examples = False

			for input_ids, labels, target_tanimoto in progress_bar:
				# input_ids, labels = input_ids.to(self.device), labels.to(self.device)
				input_ids, labels, target_tanimoto = input_ids.to(self.device), labels.to(self.device), target_tanimoto.to(self.device)
				
				logits = self.model(input_ids)
				# logits, latent_vectors, reconstruction_pairs = self.model(input_ids)

				loss = F.cross_entropy(logits.view(-1, self.vocab_size), labels.view(-1), ignore_index=0)

				total_loss += loss.item()
				progress_bar.set_postfix({'test_loss': loss.item()})

				if not printed_examples:
					predicted_ids = torch.argmax(logits, dim=-1)

					input_ids_cpu = input_ids.cpu()
					labels_cpu = labels.cpu()
					predicted_ids_cpu = predicted_ids.cpu()
					
					print("\n--- Decoded Test Examples (First Batch) ---")
					for i in range(input_ids_cpu.shape[0]):
						decoded_input = self.tokenizer.decode(input_ids_cpu[i], skip_special_tokens=True)
						
						true_label_ids = labels_cpu[i][labels_cpu[i] != 0]
						decoded_label = self.tokenizer.decode(true_label_ids, skip_special_tokens=True)

						pred_ids_for_decode = predicted_ids_cpu[i][:len(true_label_ids)]
						decoded_prediction = self.tokenizer.decode(pred_ids_for_decode, skip_special_tokens=True)
						
						print(f"\nExample {i+1}:")
						print(f"  Input	  (Reactants): {decoded_input}")
						print(f"  True Label (Products): {decoded_label}")
						print(f"  Prediction (Products): {decoded_prediction}")
					
					print("------------------------------------------")
					printed_examples = True
		
		avg_loss = total_loss / len(test_dl)
		print(f"Test Loss: {avg_loss:.4f}")
		return avg_loss
