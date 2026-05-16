import os
import json
import random
import torch
from tqdm import tqdm
from unsloth import FastVisionModel
from qwen_vl_utils import process_vision_info
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================
# Toggle this between "LFW", "CELEBA", or "PUBFIG"
DATASET_TO_TEST = "PUBFIG"  

# LFW Paths
LFW_DIR = "/mnt/storage/Data/LFW"
LFW_IMG_DIR = os.path.join(LFW_DIR, "lfw-jaw-occluded")

# CelebA Paths
CELEBA_IMG_DIR = "/mnt/storage/Data/CelebAMask-HQ/CelebA-HQ-img" 
CELEBA_IDENTITY_FILE = "identity_CelebA.txt"      

# PubFig Paths (From our generation script)
PUBFIG_JSON_FILE = "datasets/pubfig_custom_benchmark.json"

# Set this to wherever your trained LoRA adapter lives
EXPERIMENT_FOLDER = "experiments/13" 
ADAPTER_FOLDER = "experiments/13/lora_celeba_dynamic_adapter" # Update if your adapter is elsewhere
OUTPUT_FILE = f"{EXPERIMENT_FOLDER}/forensic_results_{DATASET_TO_TEST.lower()}_benchmark.json"

NUM_PAIRS_TO_TEST = 3000  # Adjust based on your generated PubFig JSON size

# ==========================================
# 1. PARSE DATASETS
# ==========================================
pairs = []

if DATASET_TO_TEST == "LFW":
    print(f"[1/3] Parsing Kaggle LFW Benchmark for Clean Test...")
    def get_original_path(name, img_num):
        return os.path.join(LFW_IMG_DIR, str(name), f"{str(name)}_{int(img_num):04d}.jpg")

    pairs_file = os.path.join(LFW_DIR, "pairs.csv")
    with open(pairs_file, "r") as f:
        lines = f.readlines()[1:] 
        for line in lines:
            parts = [p.strip() for p in line.strip().split(",") if p.strip()]
            if len(parts) == 3:
                name, img1_idx, img2_idx = parts
                pairs.append({"img1": get_original_path(name, img1_idx), "img2": get_original_path(name, img2_idx), "label": "MATCH"})
            elif len(parts) == 4:
                name1, img1_idx, name2, img2_idx = parts
                pairs.append({"img1": get_original_path(name1, img1_idx), "img2": get_original_path(name2, img2_idx), "label": "MISMATCH"})
    pairs = pairs[:NUM_PAIRS_TO_TEST]

elif DATASET_TO_TEST == "CELEBA":
    print(f"[1/3] Parsing CelebA Identities...")
    identities = defaultdict(list)
    with open(CELEBA_IDENTITY_FILE, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                identities[parts[1]].append(parts[0])
    
    valid_ids = [vid for vid, imgs in identities.items() if len(imgs) >= 2]
    
    for _ in range(NUM_PAIRS_TO_TEST // 2):
        chosen_id = random.choice(valid_ids)
        img1, img2 = random.sample(identities[chosen_id], 2)
        pairs.append({"img1": os.path.join(CELEBA_IMG_DIR, img1), "img2": os.path.join(CELEBA_IMG_DIR, img2), "label": "MATCH"})
        
    all_ids = list(identities.keys())
    for _ in range(NUM_PAIRS_TO_TEST // 2):
        id1, id2 = random.sample(all_ids, 2)
        img1, img2 = random.choice(identities[id1]), random.choice(identities[id2])
        pairs.append({"img1": os.path.join(CELEBA_IMG_DIR, img1), "img2": os.path.join(CELEBA_IMG_DIR, img2), "label": "MISMATCH"})

# --- NEW PUBFIG PARSING BLOCK ---
elif DATASET_TO_TEST == "PUBFIG":
    print(f"[1/3] Parsing PubFig Custom Benchmark from JSON...")
    try:
        with open(PUBFIG_JSON_FILE, "r") as f:
            pubfig_data = json.load(f)
            
        for item in pubfig_data:
            pairs.append({
                "img1": item["img1"],
                "img2": item["img2"],
                "label": item["ground_truth"]
            })
            
        pairs = pairs[:NUM_PAIRS_TO_TEST]
    except FileNotFoundError:
        print(f"[!] Error: Could not find {PUBFIG_JSON_FILE}. Please ensure the generation script was run.")
        exit()

# --- SANITY CHECK ---
match_count = sum(1 for p in pairs if p["label"] == "MATCH")
mismatch_count = sum(1 for p in pairs if p["label"] == "MISMATCH")

print("\n--- DATASET SUMMARY ---")
print(f"Total Pairs Loaded : {len(pairs)}")
print(f"Matches            : {match_count}")
print(f"Mismatches         : {mismatch_count}")
print("-----------------------\n")

# ==========================================
# 2. LOAD FINE-TUNED MODEL
# ==========================================
print(f"\n[2/3] Loading Dynamic Adapter on {torch.cuda.get_device_name(0)}...")
model, tokenizer = FastVisionModel.from_pretrained(
    model_name = ADAPTER_FOLDER, 
    load_in_4bit = True,
)
FastVisionModel.for_inference(model)

# ==========================================
# 3. FORENSIC INFERENCE LOOP
# ==========================================
results = []
print(f"[3/3] Running Inference on {len(pairs)} {DATASET_TO_TEST} pairs...")

SYSTEM_PROMPT = """You are an expert forensic biometric examiner. 
Analyze the two facial images provided (Subject A and Subject B). 
Step 1: First, state the obvious macro-demographic differences, specifically noting their apparent gender, age group, and skin tone.
Step 2: Next, compare their specific micro-facial attributes (bone structure, eyes, nose). 
Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

for idx, pair in enumerate(tqdm(pairs)):
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pair["img1"]},
                    {"type": "image", "image": pair["img2"]},
                    {"type": "text", "text": SYSTEM_PROMPT},
                ],
            }
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = tokenizer(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=300)
            
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = tokenizer.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        results.append({
            "pair_id": idx,
            "img1": pair["img1"],
            "img2": pair["img2"],
            "ground_truth": pair["label"],
            "vlm_report": output_text.strip()
        })

    except Exception as e:
        print(f"Error on pair {idx}: {e}")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)

print(f"\nDone! Results saved to {OUTPUT_FILE}")