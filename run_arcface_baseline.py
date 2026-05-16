import os
import json
import cv2
import numpy as np
from tqdm import tqdm
from numpy.linalg import norm
from insightface.app import FaceAnalysis

# ==========================================
# CONFIGURATION
# ==========================================
# Toggle this between "LFW" or "PUBFIG"
DATASET_TO_TEST = "PUBFIG"  

# LFW Paths
LFW_DIR = "/mnt/storage/Data/LFW"
LFW_IMG_DIR = os.path.join(LFW_DIR, "lfw-deepfunneled")

# PubFig Paths
PUBFIG_JSON_FILE = "datasets/pubfig_custom_benchmark_raw.json"

EXPERIMENT_FOLDER = "experiments/arcface_baseline"
os.makedirs(EXPERIMENT_FOLDER, exist_ok=True)

# Dynamically name the output file based on the dataset
OUTPUT_FILE = f"{EXPERIMENT_FOLDER}/arcface_results_{DATASET_TO_TEST.lower()}.json"

# We cap LFW at 6000 (official), and PubFig at whatever we generated (3000)
NUM_PAIRS_TO_TEST = 6000 if DATASET_TO_TEST == "LFW" else 3000

# ArcFace cosine similarity threshold
# 0.45 is standard for LFW. You may need to tune this slightly for PubFig.
VERIFICATION_THRESHOLD = 0.45 

# ==========================================
# 1. PARSE DATASET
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
                pairs.append({
                    "img1": get_original_path(name, img1_idx),
                    "img2": get_original_path(name, img2_idx),
                    "label": "MATCH"
                })
            elif len(parts) == 4:
                name1, img1_idx, name2, img2_idx = parts
                pairs.append({
                    "img1": get_original_path(name1, img1_idx),
                    "img2": get_original_path(name2, img2_idx),
                    "label": "MISMATCH"
                })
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
# 2. LOAD ARCFACE MODEL
# ==========================================
print("[2/3] Loading ArcFace (insightface buffalo_l) on GPU...")
app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=0, det_size=(640, 640)) 

def get_face_embedding(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    faces = app.get(img)
    if len(faces) == 0:
        raise ValueError("No face detected by InsightFace")
    
    best_face = max(faces, key=lambda f: f.det_score)
    return best_face.normed_embedding

# ==========================================
# 3. VERIFICATION LOOP
# ==========================================
results = []
print(f"[3/3] Running ArcFace Verification on {len(pairs)} {DATASET_TO_TEST} pairs...")

for idx, pair in enumerate(tqdm(pairs)):
    try:
        emb1 = get_face_embedding(pair["img1"])
        emb2 = get_face_embedding(pair["img2"])

        # Calculate Cosine Similarity
        similarity = np.dot(emb1, emb2) / (norm(emb1) * norm(emb2))
        
        # Threshold logic
        verdict = "[MATCH]" if similarity >= VERIFICATION_THRESHOLD else "[MISMATCH]"

        results.append({
            "pair_id": idx,
            "img1": pair["img1"],
            "img2": pair["img2"],
            "ground_truth": pair["label"],
            "cosine_similarity": float(similarity),
            "vlm_report": verdict # Keeping this key name so your downstream eval scripts don't break
        })

    except Exception as e:
        results.append({
            "pair_id": idx,
            "img1": pair["img1"],
            "img2": pair["img2"],
            "ground_truth": pair["label"],
            "cosine_similarity": None,
            "vlm_report": f"[ERROR: {str(e)}]"
        })

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)

print(f"\nDone! ArcFace {DATASET_TO_TEST} baseline results saved to {OUTPUT_FILE}")