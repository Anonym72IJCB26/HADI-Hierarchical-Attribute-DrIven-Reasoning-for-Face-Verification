import os
import json
import random
import pandas as pd
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================
# 1. Update these paths to match your exact directory structure
CELEBAMASK_DIR = "/mnt/storage/Data/CelebAMask-HQ"
CELEBA_DIR = "/mnt/storage/Data/CelebA-HQ"
CELEBAMASK_IMG_DIR = CELEBAMASK_DIR + "/CelebA-HQ-img" 
MAPPING_FILE = CELEBAMASK_DIR + "/CelebA-HQ-to-CelebA-mapping.txt"
IDENTITY_FILE = CELEBA_DIR + "/Anno/identity_CelebA.txt"
ATTR_FILE = CELEBAMASK_DIR + "/CelebAMask-HQ-attribute-anno.txt"

OUTPUT_JSONL = "datasets/celeba_dynamic_training_medium_ablation_b.jsonl"
NUM_PAIRS = 5000

SYSTEM_PROMPT = """You are an expert forensic biometric examiner. 
Analyze the two facial images provided (Subject A and Subject B). 
Compare their specific facial attributes. State clearly which features they share and which features differ.
Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

ACTIVE_ATTRIBUTES = {
    "Arched_Eyebrows": "arched eyebrows",
    "Bags_Under_Eyes": "bags under the eyes",
    # "Bald": "a bald head",
    # "Big_Lips": "big lips",
    # "Big_Nose": "a large nose",
    # "Chubby": "a chubby facial structure",
    # "Double_Chin": "a double chin",
    # "High_Cheekbones": "high cheekbones",
    # "Male": "gender",
    # "Narrow_Eyes": "narrow eyes",
    # "Oval_Face": "an oval face shape",
    # "Pointy_Nose": "a pointy nose",
    # "Receding_Hairline": "a receding hairline"

    # --- Transient features ---
    "Eyeglasses": "eyeglasses",
    "Smiling": "a smiling expression",
    "Heavy_Makeup": "heavy makeup",
    "Wearing_Lipstick": "lipstick",
    "Wearing_Hat": "a hat",
    "Mustache": "a mustache"
}

# ==========================================
# 1. BUILD THE THREE-WAY BRIDGE
# ==========================================
print("Building identity and mapping dictionaries...")

# A. Map Mask-HQ Index to Original CelebA Filename
mask_idx_to_orig = {}
with open(MAPPING_FILE, 'r') as f:
    lines = f.readlines()[1:]  # Skip the header row
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 3:
            idx = parts[0]          # e.g., '0'
            orig_file = parts[2]    # e.g., '119614.jpg'
            mask_idx_to_orig[idx] = orig_file

# B. Map Original CelebA Filename to True Identity
orig_to_identity = {}
with open(IDENTITY_FILE, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            orig_to_identity[parts[0]] = parts[1]

# C. Link Mask-HQ Index directly to Identity
identity_to_mask_idx = defaultdict(list)
for idx, orig_file in mask_idx_to_orig.items():
    if orig_file in orig_to_identity:
        person_id = orig_to_identity[orig_file]
        identity_to_mask_idx[person_id].append(idx)

# Filter out identities that only have 1 image (we need at least 2 for a MATCH)
valid_match_identities = {k: v for k, v in identity_to_mask_idx.items() if len(v) >= 2}
all_identities = list(identity_to_mask_idx.keys())

print(f"Found {len(mask_idx_to_orig)} mapped HQ images.")
print(f"Found {len(valid_match_identities)} identities with multiple photos for MATCH generation.")

# ==========================================
# 2. LOAD ATTRIBUTES (Linked to Original Filename)
# ==========================================
print("Loading CelebA Attributes...")
df_attrs = pd.read_csv(ATTR_FILE, sep='\s+', skiprows=1)
df_attrs.index = df_attrs.index.astype(str)

# ==========================================
# 3. DYNAMIC TEXT GENERATOR
# ==========================================
def generate_report(orig_a, orig_b, is_match):
    row_a = df_attrs.loc[f"{idx_a}.jpg"]
    row_b = df_attrs.loc[f"{idx_b}.jpg"]
    
    shared_traits = []
    a_only = []
    b_only = []
    
    for attr, grammar in ACTIVE_ATTRIBUTES.items():
        val_a = row_a[attr]
        val_b = row_b[attr]
        if val_a == 1 and val_b == 1:
            shared_traits.append(grammar)
        elif val_a == 1 and val_b == -1:
            a_only.append(grammar)
        elif val_a == -1 and val_b == 1:
            b_only.append(grammar)

    # Build the report based on the TRUE ground truth identity
    if is_match:
        if shared_traits:
            text = f"Forensic analysis confirms consistent geometric profiles. Both subjects clearly share defining structural features, such as {', '.join(shared_traits[:3])}. "
        else:
            text = "Forensic analysis confirms consistent geometric profiles across the evaluated baseline structures. "
        
        # Even if it's the same person, lighting/pose might cause slight attribute variations. 
        # We teach the model to ignore minor discrepancies if the core identity matches.
        if a_only or b_only:
            text += "While there are minor transient variations in the captures, the underlying biometrics align perfectly.\n\n[MATCH]"
        else:
            text += "No structural discrepancies were found. Their facial profiles align perfectly.\n\n[MATCH]"
            
    else: # MISMATCH
        if shared_traits:
            text = f"While both individuals share superficial features such as {', '.join(shared_traits[:2])}, a strict structural evaluation reveals critical discrepancies. "
        else:
            text = "An evaluation of the core biometrics reveals no shared structural traits between the two subjects. "
            
        diff_sentences = []
        if a_only:
            diff_sentences.append(f"Subject A exhibits {', '.join(a_only[:2])}, which Subject B lacks.")
        if b_only:
            diff_sentences.append(f"Conversely, Subject B possesses {', '.join(b_only[:2])}, which is not present in Subject A.")
            
        text += f"{' '.join(diff_sentences)} These geometric differences confirm they are distinct individuals.\n\n[MISMATCH]"
        
    return text

# ==========================================
# 4. GENERATE GROUND TRUTH PAIRS
# ==========================================
print(f"Generating {NUM_PAIRS} identity-anchored pairs...")
training_data = []

# Generate MATCH pairs
for _ in range(NUM_PAIRS // 2):
    person_id = random.choice(list(valid_match_identities.keys()))
    idx_a, idx_b = random.sample(valid_match_identities[person_id], 2)
    
    # Pass the idx directly
    report = generate_report(idx_a, idx_b, is_match=True)
    training_data.append((f"{idx_a}.jpg", f"{idx_b}.jpg", report))

# Generate MISMATCH pairs
for _ in range(NUM_PAIRS // 2):
    id_a, id_b = random.sample(all_identities, 2)
    idx_a = random.choice(identity_to_mask_idx[id_a])
    idx_b = random.choice(identity_to_mask_idx[id_b])
    
    # Pass the idx directly
    report = generate_report(idx_a, idx_b, is_match=False)
    training_data.append((f"{idx_a}.jpg", f"{idx_b}.jpg", report))

random.shuffle(training_data)

# ==========================================
# 5. WRITE TO JSONL
# ==========================================
print(f"Writing dataset to {OUTPUT_JSONL}...")
with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
    for img1_name, img2_name, response in training_data:
        json_obj = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": os.path.join(CELEBAMASK_IMG_DIR, img1_name)},
                        {"type": "image", "image": os.path.join(CELEBAMASK_IMG_DIR, img2_name)},
                        {"type": "text", "text": SYSTEM_PROMPT}
                    ]
                },
                {"role": "assistant", "content": [{"type": "text", "text": response}]}
            ]
        }
        f.write(json.dumps(json_obj, ensure_ascii=False) + "\n")

print("Done! Dataset is scientifically anchored to true identities.")