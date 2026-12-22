import copy
import math

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset


class _TextDataset(Dataset):
    """Pre-tokenized causal LM dataset with dynamic padding done in collate_fn."""

    def __init__(self, texts: list[str], tokenizer, max_length: int = 256) -> None:
        self.items: list[list[int]] = []
        eos_id = tokenizer.eos_token_id
        for text in texts:
            if not text or not text.strip():
                continue
            ids = tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length - 1 if eos_id is not None else max_length,
            )
            if eos_id is not None:
                ids.append(eos_id)
            if len(ids) >= 2:
                self.items.append(ids)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> list[int]:
        return self.items[idx]


def _make_collate_fn(pad_token_id: int):
    def collate_fn(batch: list[list[int]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, ids in enumerate(batch):
            length = len(ids)
            t = torch.tensor(ids, dtype=torch.long)
            input_ids[i, :length] = t
            attention_mask[i, :length] = 1
            labels[i, :length] = t
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate_fn


@torch.no_grad()
def _eval_loss(model, dataloader: DataLoader, device: torch.device, use_amp: bool) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        # Number of valid shifted label tokens in this batch
        n_tokens = int((labels[:, 1:] != -100).sum().item())
        if n_tokens == 0:
            continue
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += float(outputs.loss.item()) * n_tokens
        total_tokens += n_tokens
    if was_training:
        model.train()
    return total_loss / max(total_tokens, 1)


def train(model, tokenizer, train_texts, val_texts):
    """Fine-tune `model` on `train_texts` (TinyStories samples).

    Uses LoRA on DistilGPT2 attention projections (`c_attn`, `c_proj`) with
    fp32 trainable adapters, fp16 autocast on CUDA, dynamic batch padding,
    AdamW with cosine LR decay + warmup, gradient clipping, and best-val
    adapter restoration before merging back into the base model.

    Args:
        model:        AutoModelForCausalLM (distilgpt2), cuda + fp16.
        tokenizer:    matching AutoTokenizer.
        train_texts:  list[str]  -- TinyStories train samples
        val_texts:    list[str]  -- TinyStories val samples

    Returns:
        The trained model.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    device = next(model.parameters()).device
    orig_dtype = next(model.parameters()).dtype
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and orig_dtype == torch.float16

    # Hyperparameters tuned for distilgpt2 on a T4 within the 60s Run / 120s Submit budget.
    max_length = 256
    batch_size = 8
    grad_accum = 2
    epochs = 3
    lr = 8e-4
    weight_decay = 0.01
    warmup_ratio = 0.1
    max_grad_norm = 1.0

    collate_fn = _make_collate_fn(tokenizer.pad_token_id)
    train_ds = _TextDataset(train_texts, tokenizer, max_length=max_length)
    val_ds = _TextDataset(val_texts, tokenizer, max_length=max_length)
    if len(train_ds) == 0:
        return model

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=use_cuda,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=use_cuda,
        )
        if len(val_ds) > 0
        else None
    )

    # Disable KV cache during training for lower memory and faster backward pass.
    orig_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["c_attn", "c_proj"],
        fan_in_fan_out=True,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)

    # Keep trainable LoRA parameters in fp32 for stable AdamW updates on fp16 T4 models.
    trainable_params = []
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
            trainable_params.append(p)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(steps_per_epoch * epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val = float("inf")
    best_lora_state = None
    if val_loader is not None:
        best_val = _eval_loss(peft_model, val_loader, device, use_amp)
        best_lora_state = {k: copy.deepcopy(v.detach()) for k, v in peft_model.named_parameters() if v.requires_grad}

    peft_model.train()
    for _epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        if val_loader is not None:
            val_loss = _eval_loss(peft_model, val_loader, device, use_amp)
            if val_loss < best_val:
                best_val = val_loss
                best_lora_state = {
                    k: copy.deepcopy(v.detach()) for k, v in peft_model.named_parameters() if v.requires_grad
                }

    if best_lora_state is not None:
        with torch.no_grad():
            for name, param in peft_model.named_parameters():
                if name in best_lora_state:
                    param.copy_(best_lora_state[name])

    # Merge LoRA weights back into the base model and restore original dtype/config.
    merged = peft_model.merge_and_unload()
    merged.config.use_cache = orig_use_cache
    merged = merged.to(device=device, dtype=orig_dtype)
    merged.eval()
    return merged
