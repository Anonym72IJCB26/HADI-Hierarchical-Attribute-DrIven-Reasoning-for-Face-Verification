import os
import json
import torch
from tqdm import tqdm
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig

# ==========================================
# CONFIGURATION
# ==========================================
# Toggle this between "LFW" or "PUBFIG"
DATASET_TO_TEST = "PUBFIG"  

# LFW Paths
LFW_DIR = "/mnt/storage/Data/LFW"
LFW_IMG_DIR = os.path.join(LFW_DIR, "lfw-deepfunneled")

# PubFig Paths
PUBFIG_JSON_FILE = "datasets/pubfig_custom_benchmark.json"

# The state-of-the-art open-weights baseline
MODEL_ID = "llava-hf/llava-v1.6-mistral-7b-hf"

EXPERIMENT_FOLDER = "experiments/llava_baseline"
os.makedirs(EXPERIMENT_FOLDER, exist_ok=True)

# Dynamically name output file
OUTPUT_FILE = f"{EXPERIMENT_FOLDER}/llava_next_zeroshot_results_{DATASET_TO_TEST.lower()}.json"

# We cap LFW at 6000 (official), and PubFig at whatever we generated (3000)
NUM_PAIRS_TO_TEST = 6000 if DATASET_TO_TEST == "LFW" else 3000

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
# 2. LOAD LLaVA-NeXT (4-BIT QUANTIZED)
# ==========================================
print(f"[2/3] Loading {MODEL_ID} in 4-bit for RTX 4090 compatibility...")

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto"
)
model.eval()

# ==========================================
# 3. ZERO-SHOT INFERENCE LOOP
# ==========================================
results = []
print(f"[3/3] Running Zero-Shot Inference on {len(pairs)} {DATASET_TO_TEST} pairs...")

SYSTEM_PROMPT = """You are an expert forensic biometric examiner. 
Analyze the two facial images provided. 
Compare their specific facial attributes. State clearly which features they share and which features differ.
Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

for idx, pair in enumerate(tqdm(pairs)):
    try:
        image1 = Image.open(pair["img1"]).convert("RGB")
        image2 = Image.open(pair["img2"]).convert("RGB")

        # LLaVA-NeXT supports native multi-image via HuggingFace chat templates
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": SYSTEM_PROMPT},
                ],
            },
        ]
        
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

        inputs = processor(
            images=[image1, image2], 
            text=prompt, 
            return_tensors="pt"
        ).to("cuda", torch.float16)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs, 
                max_new_tokens=300,
                do_sample=False, # Deterministic evaluation
                temperature=0.0
            )
            
        # Decode only the generated response (slice off the input prompt)
        input_length = inputs["input_ids"].shape[1]
        generated_text = processor.decode(output_ids[0][input_length:], skip_special_tokens=True)

        results.append({
            "pair_id": idx,
            "img1": pair["img1"],
            "img2": pair["img2"],
            "ground_truth": pair["label"],
            "vlm_report": generated_text.strip()
        })

    except Exception as e:
        print(f"Error on pair {idx}: {e}")

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)

print(f"\nDone! LLaVA-NeXT zero-shot baseline results saved to {OUTPUT_FILE}")