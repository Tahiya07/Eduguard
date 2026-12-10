"""CPU-only, on-device LoRA fine-tuning from teacher-confirmed Bloom labels."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Callable


def _split_indices(labels: list[int], seed: int = 42) -> tuple[list[int], list[int]]:
	by_label: dict[int, list[int]] = {}
	for index, label in enumerate(labels):
		by_label.setdefault(label, []).append(index)
	rng = random.Random(seed)
	train: list[int] = []
	valid: list[int] = []
	for indices in by_label.values():
		rng.shuffle(indices)
		if len(indices) >= 3:
			count = max(1, round(len(indices) * 0.2))
			valid.extend(indices[:count])
			train.extend(indices[count:])
		else:
			train.extend(indices)
	if len(valid) < 2 or len({labels[i] for i in valid}) < 2:
		raise ValueError("Add confirmed questions from at least two Bloom levels, with enough examples for a local validation split, before training.")
	return train, valid


def train_local_bloom(
	rows: list[dict], base_model: Path, output_dir: Path,
	progress: Callable[[int, int, str], None],
) -> dict:
	"""Fine-tune a small LoRA adapter on CPU, promote only if local holdout accuracy holds."""
	import numpy as np
	import torch
	from peft import LoraConfig, TaskType, get_peft_model
	from transformers import AutoModelForSequenceClassification, AutoTokenizer

	from backend.label_store import BLOOM_LEVELS
	from predict_bloom import build_prompt

	if len(rows) < 30:
		raise ValueError(f"Local training needs 30 unique confirmed questions; this PC has {len(rows)}.")
	label_ids = {name: idx for idx, name in enumerate(BLOOM_LEVELS)}
	questions = [str(row["question"]) for row in rows]
	labels = [label_ids[str(row["bloom_level"])] for row in rows]
	if len(set(labels)) < 2:
		raise ValueError("Confirm questions at two or more Bloom levels before training.")
	train_ids, valid_ids = _split_indices(labels)

	# Keep training on the CPU even on machines with a CUDA device. The teacher explicitly opted in
	# after the app warned that this background job uses local CPU and memory.
	torch.manual_seed(42)
	torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
	tokenizer = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True, trust_remote_code=True, use_fast=False)
	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token
	model = AutoModelForSequenceClassification.from_pretrained(
		str(base_model), local_files_only=True, trust_remote_code=True, torch_dtype=torch.float32,
	)
	model.config.pad_token_id = tokenizer.pad_token_id
	model = get_peft_model(model, LoraConfig(
		task_type=TaskType.SEQ_CLS, r=4, lora_alpha=8, lora_dropout=0.1,
		target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
		modules_to_save=["score"],
	))
	model.to(torch.device("cpu"))
	texts = [build_prompt(question) for question in questions]
	encoded = tokenizer(texts, truncation=True, max_length=192, padding=True, return_tensors="pt")
	y = torch.tensor(labels, dtype=torch.long)

	def accuracy(indices: list[int]) -> float:
		model.eval()
		correct = 0
		with torch.no_grad():
			for index in indices:
				output = model(input_ids=encoded["input_ids"][index:index + 1],
				               attention_mask=encoded["attention_mask"][index:index + 1])
				correct += int(output.logits.argmax(dim=-1).item() == labels[index])
		return correct / max(1, len(indices))

	base_accuracy = accuracy(valid_ids)
	model.train()
	trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
	optimizer = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.01)
	counts = np.bincount([labels[i] for i in train_ids], minlength=len(BLOOM_LEVELS)).astype(np.float32)
	weights = np.zeros_like(counts)
	present = counts > 0
	weights[present] = len(train_ids) / (present.sum() * counts[present])
	class_weights = torch.tensor(weights, dtype=torch.float32)
	epochs = 2
	batch_size = 2
	total_steps = epochs * math.ceil(len(train_ids) / batch_size)
	step = 0
	started = time.monotonic()
	for epoch in range(epochs):
		order = train_ids.copy()
		random.Random(42 + epoch).shuffle(order)
		for offset in range(0, len(order), batch_size):
			batch = order[offset:offset + batch_size]
			optimizer.zero_grad(set_to_none=True)
			out = model(input_ids=encoded["input_ids"][batch], attention_mask=encoded["attention_mask"][batch])
			loss = torch.nn.functional.cross_entropy(out.logits, y[batch], weight=class_weights)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(trainable, 1.0)
			optimizer.step()
			step += 1
			progress(step, total_steps, f"CPU training, pass {epoch + 1} of {epochs}")

	candidate_accuracy = accuracy(valid_ids)
	if candidate_accuracy + 1e-9 < base_accuracy:
		return {"promoted": False, "base_accuracy": round(base_accuracy, 4),
		        "candidate_accuracy": round(candidate_accuracy, 4), "validation_count": len(valid_ids),
		        "training_seconds": round(time.monotonic() - started, 1),
		        "message": "The local candidate did not improve validation accuracy, so the current classifier stays active."}

	output_dir.mkdir(parents=True, exist_ok=False)
	merged = model.merge_and_unload()
	# Keep promoted checkpoints compact on disk. Runtime loading explicitly selects
	# float32 when CUDA is unavailable, so CPU inference remains FP32.
	merged.to(dtype=torch.float16, device=torch.device("cpu"))
	merged.config.torch_dtype = torch.float16
	merged.save_pretrained(str(output_dir), safe_serialization=True)
	tokenizer.save_pretrained(str(output_dir))
	return {"promoted": True, "model_dir": str(output_dir),
	        "base_accuracy": round(base_accuracy, 4), "candidate_accuracy": round(candidate_accuracy, 4),
	        "validation_count": len(valid_ids), "training_seconds": round(time.monotonic() - started, 1),
	        "message": "The candidate passed the local holdout check and is active on this PC."}
