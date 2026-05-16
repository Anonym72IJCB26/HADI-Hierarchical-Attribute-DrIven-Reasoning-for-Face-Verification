"""
    Run finetune with the dynamically created celebamask-attribute data
"""
import os
import json
from datetime import datetime
import torch
from unsloth import FastVisionModel, UnslothVisionDataCollator, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from PIL import Image

# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================
MODEL = "Qwen3-VL-8B-Instruct"
# MODEL = "Qwen2.5-VL-3B-Instruct"
EXPERIMENT_NAME = f"celeba_dynamic_3epochs_{MODEL}_largedataset_ablationb"
EXPERIMENT_ID = 4
EXPERIMENT_DIR = f"experiments/{EXPERIMENT_ID}"
DATASET_FILE = "datasets/celeba_dynamic_training_large_ablation_b.jsonl"
OUTPUT_ADAPTER_DIR = f"{EXPERIMENT_DIR}/lora_celeba_dynamic_adapter"

# LoRA Parameters
LORA_R = 32
LORA_ALPHA = 32

# Training Parameters
BATCH_SIZE = 32
GRAD_ACCUM = 1
EPOCHS = 3
LEARNING_RATE = 2e-5
WARMUP_STEPS = 100

os.makedirs(EXPERIMENT_DIR, exist_ok=True)

# ==========================================
# 2. AUTOMATED EXPERIMENT LOGGING
# ==========================================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"experiments/{EXPERIMENT_ID}/experiment_{EXPERIMENT_NAME}_{timestamp}.json"

experiment_log = {
    "experiment_name": EXPERIMENT_NAME,
    "timestamp": timestamp,
    "model": f"unsloth/{MODEL}",
    "dataset": DATASET_FILE,
    "hyperparameters": {
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "batch_size_per_device": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
        "num_train_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": WARMUP_STEPS,
        "optimizer": "adamw_8bit"
    }
}

with open(log_filename, "w") as f:
    json.dump(experiment_log, f, indent=4)
print(f"[*] Hyperparameters logged to: {log_filename}")

# ==========================================
# 3. LOAD MODEL
# ==========================================
print("[*] Loading FastVisionModel...")
model, tokenizer = FastVisionModel.from_pretrained(
    model_name = f"unsloth/{MODEL}", 
    load_in_4bit = True,
    use_gradient_checkpointing = "unsloth",
)

# ==========================================
# 4. ADD LORA ADAPTERS
# ==========================================
# Initially, finetune values are False, True, True, True
model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers = False, 
    finetune_language_layers = True,
    finetune_attention_modules = True,
    # ATTENTION: finetune_mlp_modules changed for ablation
    finetune_mlp_modules = True,
    r = LORA_R,             
    lora_alpha = LORA_ALPHA,    
    lora_dropout = 0,
    bias = "none",
    random_state = 3407,
    use_rslora = True,  
    loftq_config = None,
)

# ==========================================
# 5. PREPARE MULTIMODAL DATASET
# ==========================================
print(f"[*] Loading dataset: {DATASET_FILE}")
dataset = load_dataset("json", data_files=DATASET_FILE, split="train")

# def load_images(example):
#     for message in example['messages']:
#         for content in message['content']:
#             if content['type'] == 'image' and isinstance(content['image'], str):
#                 try:
#                     content['image'] = Image.open(content['image']).convert("RGB")
#                 except Exception as e:
#                     print(f"Error loading image: {content['image']} - {e}")
#     return example

# def load_images(example):
#     for message in example['messages']:
#         for content in message['content']:
#             if content['type'] == 'image' and isinstance(content['image'], str):
#                 try:
#                     # 1. Open the image
#                     img = Image.open(content['image']).convert("RGB")
#                     
#                     # Resize it immediately to save RAM
#                     # 512x512 is plenty of resolution for facial biometrics
#                     img = img.resize((512, 512), Image.Resampling.LANCZOS)
#                     
#                     # 3. Save the tiny image back to the dataset
#                     content['image'] = img
#                 except Exception as e:
#                     print(f"Error loading image: {content['image']} - {e}")
#     return example
# 
# dataset = dataset.map(
#     load_images, 
#     batched=False,
#     writer_batch_size=5000,
#     keep_in_memory=True,
# )

# ==========================================
# 6. TRAIN
# ==========================================
print("[*] Starting Training...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    data_collator = UnslothVisionDataCollator(model, tokenizer), 
    train_dataset = dataset,
    dataset_text_field = "", 
    dataset_kwargs = {"skip_prepare_dataset": True}, 
    args = SFTConfig(
        per_device_train_batch_size = BATCH_SIZE, 
        gradient_accumulation_steps = GRAD_ACCUM, 
        warmup_steps = WARMUP_STEPS,  
        num_train_epochs = EPOCHS, 
        learning_rate = LEARNING_RATE,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 5,
        optim = "adamw_8bit", 
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        remove_unused_columns = False, 
    ),
)

trainer.train()

# ==========================================
# 7. SAVE ADAPTER
# ==========================================
print(f"[*] Saving custom adapter to {OUTPUT_ADAPTER_DIR}...")
model.save_pretrained(OUTPUT_ADAPTER_DIR)
tokenizer.save_pretrained(OUTPUT_ADAPTER_DIR)
print("[*] Done! Training complete.")