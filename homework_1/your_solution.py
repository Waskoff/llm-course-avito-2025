import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    default_data_collator
)
import torch
import wandb
import time


# Don't change this parameter
MAX_TRAINING_TIME_SECONDS = 60 * 30
MAX_LENGTH = 512
INPUT_IDS = 'input_ids'
ATTENTION_MASK = 'attention_mask'
LABELS = 'labels'

# Don't change these parameters
TOKENIZER_NAME = "ai-forever/rugpt3small_based_on_gpt2"
OUTPUT_DIR = "./output_dir"
NUM_SHARDS = 32
VALIDATION_SIZE = 5000


# TODO: Configure training parameters
TRAINING_CONFIG = {
    'output_dir': f'{OUTPUT_DIR}/gpt2-1b-russian',
    'optim': 'adamw_torch',
    'num_train_epochs': 1,
    'per_device_train_batch_size': 4,
    'save_steps': 10,
    'save_total_limit': 20,
    'learning_rate': 5e-5,
    'weight_decay': 0.01,
    'warmup_steps': 200,
    'logging_steps': 1,
    'eval_steps': 10,
    'eval_strategy': 'steps',
    'load_best_model_at_end': True,
    'metric_for_best_model': 'eval_loss',
    'gradient_checkpointing': False,
    'gradient_accumulation_steps': 1,
    'dataloader_num_workers': 4,
    'torch_compile': True,
    'report_to': 'wandb',
}

# Лучшие параметры из Optuna/ручного подбора для 30-мин запуска на 1×A100
BEST_PARAMS = {
    'per_device_train_batch_size': 8,
    'gradient_accumulation_steps': 2,
    'learning_rate': 2e-4,
    'lr_scheduler_type': 'linear',
    'optim': 'adamw_torch',
    'warmup_ratio': 0.05,
    'weight_decay': 0.1,
    'torch_compile': True,
    'bf16': True,
    'gradient_checkpointing': True,
    # Частота логов/валидации/сохранения
    'eval_strategy': 'steps',
    'eval_steps': 1100,
    'logging_steps': 200,
    'save_strategy': 'steps',
    'save_steps': 1100,
    'save_total_limit': 1,
    # Лучший чекпоинт по метрике
    'load_best_model_at_end': True,
    'metric_for_best_model': 'eval_loss',
    'greater_is_better': False,
}


class TimeoutCallback(TrainerCallback):
    """Callback to stop training after a specified timeout."""
    def __init__(self, timeout_seconds):
        self.timeout_seconds = timeout_seconds
        self.start_time = None
    
    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
    
    def on_step_end(self, args, state, control, **kwargs):
        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            if elapsed > self.timeout_seconds:
                control.should_training_stop = True
                print(f"Training stopped after {elapsed:.2f} seconds")
        return control


def prepare_tokenizer():
    """
    TODO: Implement tokenizer preparation.
    - Load the tokenizer from TOKENIZER_NAME
    - Set pad_token to eos_token
    - Return the tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    # GPT2-based tokenizer has no pad token; use eos as pad for causal LM
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def tokenize_function(examples, tokenizer):
    """
    TODO: Implement tokenization function.
    - Tokenize the text with truncation and padding to MAX_LENGTH
    - Create labels from input_ids
    - Return dictionary with 'labels', 'input_ids', and 'attention_mask'
    """
    texts = examples.get('text', None)
    if texts is None:
        # Fallback: try common field names if schema differs
        for candidate_key in ['content', 'article', 'body']:
            if candidate_key in examples:
                texts = examples[candidate_key]
                break
    if texts is None:
        raise ValueError("No text field found in examples for tokenization")

    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=MAX_LENGTH,
        return_attention_mask=True,
    )

    # Create labels from input_ids and mask out paddings with -100
    labels = []
    for input_ids, attn in zip(encodings[INPUT_IDS], encodings[ATTENTION_MASK]):
        masked = [tid if mask == 1 else -100 for tid, mask in zip(input_ids, attn)]
        labels.append(masked)
    encodings[LABELS] = labels
    return encodings


def save_as_parquets(ds, output_dir=OUTPUT_DIR, num_shards=NUM_SHARDS):
    """
    TODO: Implement saving dataset as parquet shards.
    - Create output directory if it doesn't exist
    - Split dataset into num_shards shards
    - Save each shard as a parquet file with format: {output_dir}/{index:05d}.parquet
    """
    os.makedirs(output_dir, exist_ok=True)
    total_rows = len(ds)
    if total_rows == 0:
        raise ValueError("Empty dataset after tokenization; nothing to save")
    shard_size = (total_rows + num_shards - 1) // num_shards
    for shard_index in range(num_shards):
        start = shard_index * shard_size
        end = min(start + shard_size, total_rows)
        if start >= end:
            break
        shard = ds.select(range(start, end))
        shard_path = os.path.join(output_dir, f"{shard_index:05d}.parquet")
        shard.to_parquet(shard_path)


def prepare_dataset():
    """
    TODO: Implement dataset preparation.
    - Load the Wikipedia dataset: "wikimedia/wikipedia", "20231101.ru", split="train"
    - Tokenize the dataset using tokenize_function
    - Save as parquet files
    """
    dataset = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train")
    tokenizer = prepare_tokenizer()
    tokenized = dataset.map(
        lambda batch: tokenize_function(batch, tokenizer),
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=os.cpu_count() or 1,
        desc="Tokenizing",
    )
    save_as_parquets(tokenized, output_dir=OUTPUT_DIR, num_shards=NUM_SHARDS)



def load_tokenized_dataset(data_dir=OUTPUT_DIR):
    """
    TODO: Implement loading of tokenized dataset from parquet files.
    - List all parquet files in data_dir
    - Load them using load_dataset('parquet', data_files=...)
    - Return the 'train' split
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    parquet_files = [
        os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.parquet')
    ]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    parquet_files.sort()
    return load_dataset('parquet', data_files=parquet_files, split='train')


def split_dataset(dataset, validation_size=VALIDATION_SIZE):
    dataset_size = len(dataset)
    train_dataset = dataset.select(range(validation_size, dataset_size))
    eval_dataset = dataset.select(range(validation_size))
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")
    
    return train_dataset, eval_dataset


def create_model(tokenizer):
    # Don't change this parameter
    MODEL_CONFIG = {
        'hidden_size': 2048,
        'num_hidden_layers': 12,
        'num_attention_heads': 16,
        'num_key_value_heads': 8,
        'intermediate_size': 8192,
        'head_dim': 128,
        'hidden_act': 'silu',
        'initializer_range': 0.02,
        'scale_attn_weights': True,
        'use_cache': True,
    }

    config = Qwen3Config(
        vocab_size=tokenizer.vocab_size,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **MODEL_CONFIG
    )
    
    model = Qwen3ForCausalLM._from_config(
        config,
        attn_implementation='flash_attention_2',
        torch_dtype=torch.bfloat16
    )
    # Для обучения отключаем кеш (особенно важно с gradient_checkpointing)
    model.config.use_cache = False
    
    print(f"Model pad token id: {model.config.pad_token_id}")
    
    with torch.no_grad():
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total params: {total_params:,}")
    
    return model


def initialize_wandb():
    wandb.init(
        project="your_project_name",
        name="bs",
        settings=wandb.Settings(
            http_proxy=os.getenv('AVITO_HTTP_PROXY'),
            https_proxy=os.getenv('AVITO_HTTPS_PROXY'),
            # Use WANDB_MODE if provided (e.g., 'offline')
            _disable_stats=False,
        ),
        mode=os.getenv('WANDB_MODE', 'online')
    )
 



def train_model():
    """Запуск обучения с зафиксированными лучшими параметрами (BEST_PARAMS - поменяйте на свои парамтеры).
    """
    cfg = dict(BEST_PARAMS)
    cfg.setdefault('output_dir', f"{OUTPUT_DIR}/runs/best_from_optuna_eval1100")
    return train_model_with_overrides(cfg, generate_demo=True)


def train_model_with_overrides(overrides: dict, generate_demo: bool = False) -> dict:
    """Запуск обучения с переопределением части TRAINING_CONFIG - это нужно для оптуны"""
    # TF32 для ускорения
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Инициализируем W&B (офлайн/онлайн в зависимости от окружения)
    wandb_key = os.getenv('WANDB_API_KEY')
    wandb_ok = False
    if wandb_key:
        try:
            initialize_wandb()
            wandb_ok = True
        except Exception:
            try:
                os.environ['WANDB_MODE'] = 'offline'
                initialize_wandb()
                wandb_ok = True
                print("W&B fallback: running in offline mode")
            except Exception:
                print("W&B disabled: cannot init even in offline mode")

    tokenizer = prepare_tokenizer()
    dataset = load_tokenized_dataset(OUTPUT_DIR)
    train_dataset, eval_dataset = split_dataset(dataset, VALIDATION_SIZE)
    model = create_model(tokenizer)

    cfg = dict(TRAINING_CONFIG)
    resume_path = overrides.get('resume_from_checkpoint')
    for k, v in overrides.items():
        if k == 'resume_from_checkpoint':
            continue
        cfg[k] = v
    if 'warmup_ratio' in cfg:
        cfg.pop('warmup_steps', None)
    if wandb_ok:
        cfg['report_to'] = 'wandb'
    else:
        cfg['report_to'] = 'none'
    cfg.setdefault('bf16', True)
    args = TrainingArguments(**cfg)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        callbacks=[TimeoutCallback(timeout_seconds=MAX_TRAINING_TIME_SECONDS)]
    )

    trainer.train(resume_from_checkpoint=resume_path)
    eval_results = trainer.evaluate()
    print(f"Final evaluation results (overrides): {eval_results}")

    try:
        final_dir = os.path.join(args.output_dir, "checkpoint-final")
        os.makedirs(final_dir, exist_ok=True)
        trainer.save_model(final_dir)
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(final_dir)
    except Exception as e:
        print(f"Warning: final save failed: {e}")

    if generate_demo:
        try:
            model.eval()
            prompt = "Какие цвета ты знаешь? Что тебе нравится больше всего?"
            inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                )
            text = tokenizer.decode(generated[0], skip_special_tokens=True)
            print("\n=== Generation sample ===\n" + text + "\n==========================\n")
        except Exception as e:
            print(f"Generation failed: {e}")

    try:
        wandb.finish()
    except Exception:
        pass
    return eval_results


 


if __name__ == "__main__":
    # Подготовка датасета при необходимости:
    # prepare_dataset()
    # Основной запуск:
    train_model()