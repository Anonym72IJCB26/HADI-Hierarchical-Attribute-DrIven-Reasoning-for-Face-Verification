import json
import re
import numpy as np

# ==========================================
# 1. DEFINE THE BIOMETRIC TAXONOMY
# ==========================================
# We use \b (word boundaries) for short words like male/old to ensure 
# we don't accidentally match substrings (like finding "male" inside "female").
TARGET_ATTRIBUTES = {
    # --- Micro Attributes ---
    "High_Cheekbones": [r"high cheekbones", r"high cheekbone", r"prominent cheekbone"],
    "Pointy_Nose": [r"a pointy nose", r"pointy nose", r"sharp nose"],
    "Big_Nose": [r"a large nose", r"big nose", r"large nose", r"broad nose"],
    "Chubby": [r"a chubby facial structure", r"chubby", r"round face", r"wide jawline"],
    "Double_Chin": [r"a double chin", r"double chin", r"heavy lower jaw"],
    "Oval_Face": [r"an oval face shape", r"oval face", r"elongated face"],
    "Narrow_Eyes": [r"narrow eyes", r"squint", r"small eyes", r"thin eyes"],
    
    # --- Macro Attributes (Positive Ground Truth) ---
    "Male": [r"\bmale\b", r"\bman\b", r"\bgentleman\b", r"\bboy\b", r"\bguy\b"],
    "Young": [r"\byoung\b", r"\byounger\b", r"\byouth\b"],
    "Pale_Skin": [r"pale skin", r"fair skin", r"light skin"],
    
    # --- Macro Attributes (Inverse Logic) ---
    "Female": [r"\bfemale\b", r"\bwoman\b", r"\blady\b", r"\bgirl\b"],
    "Older": [r"\bolder\b", r"\bold\b", r"\belderly\b"],
    "Bright_Skin": [r"bright skin", r"dark skin", r"darker skin"]
}

# Map the inverse claims back to the LFWA ground truth keys they contradict
INVERSE_LOGIC_MAP = {
    "Female": "Male",
    "Older": "Young",
    "Bright_Skin": "Pale_Skin"
}

# --- OCCLUSION CATEGORY MAPPING ---
EYE_ATTRIBUTES = {"Narrow_Eyes"}
NOSE_ATTRIBUTES = {"Pointy_Nose", "Big_Nose"}
JAW_ATTRIBUTES = {"Chubby", "Double_Chin"}

# ==========================================
# 2. CONFIGURATION
# ==========================================
EXPERIMENT_ID = "9"

VLM_RESULTS_FILE = f"experiments/{EXPERIMENT_ID}/forensic_results_lfw_jaw_occluded_3epochs.json"
GROUND_TRUTH_ATTR_FILE = "/mnt/storage/Data/LFW/lfwa_micro_attributes.json" 

def load_data():
    with open(VLM_RESULTS_FILE, 'r') as f:
        results = json.load(f)
    with open(GROUND_TRUTH_ATTR_FILE, 'r') as f:
        gt_attrs = json.load(f)
    return results, gt_attrs

def check_attribute_mentioned(text, attribute_key):
    """Returns True if any synonym of the attribute is found in the text."""
    text_lower = text.lower()
    synonyms = TARGET_ATTRIBUTES[attribute_key]
    for syn in synonyms:
        if re.search(syn, text_lower):
            return True
    return False

# ==========================================
# 3. EVALUATION LOOP (PRECISION FOCUSED)
# ==========================================
def evaluate_faithfulness():
    results, gt_attrs = load_data()
    
    precision_scores = []
    total_claims_made = 0
    total_false_claims = 0
    
    # --- NEW: Counters for specific regions ---
    total_eye_claims = 0
    total_nose_claims = 0
    total_jaw_claims = 0
    
    print(f"Evaluating CoT Precision for {len(results)} reports...")

    for item in results:
        report = item["vlm_report"]
        img1_path = item["img1"]
        
        if item["ground_truth"] != "MATCH":
            continue
            
        relative_path_key = "lfw-deepfunneled/" + img1_path.split("lfw-deepfunneled/")[-1]
            
        # 1. Get the ground truth attributes for this image
        actual_attributes = set(gt_attrs.get(relative_path_key, []))
        
        # 2. Extract every structural and macro claim the model made in the text
        claims_made = []
        for attr_key in TARGET_ATTRIBUTES.keys():
            if check_attribute_mentioned(report, attr_key):
                claims_made.append(attr_key)
                
                # --- NEW: Categorize the claim for occlusion tracking ---
                if attr_key in EYE_ATTRIBUTES:
                    total_eye_claims += 1
                elif attr_key in NOSE_ATTRIBUTES:
                    total_nose_claims += 1
                elif attr_key in JAW_ATTRIBUTES:
                    total_jaw_claims += 1
                
        # 3. Calculate Precision for this specific report
        if len(claims_made) > 0:
            valid_claims = 0
            for claim in claims_made:
                
                # SPECIAL CASE: Inverse grading for Female, Older, and Bright Skin
                if claim in INVERSE_LOGIC_MAP:
                    base_lfwa_key = INVERSE_LOGIC_MAP[claim]
                    # The inverse claim is TRUE if the base attribute is NOT in the ground truth
                    if base_lfwa_key not in actual_attributes:
                        valid_claims += 1
                    else:
                        total_false_claims += 1
                
                # STANDARD CASE: Positive grading
                else:
                    if claim in actual_attributes:
                        valid_claims += 1
                    else:
                        total_false_claims += 1
                    
            precision = valid_claims / len(claims_made)
            precision_scores.append(precision)
            total_claims_made += len(claims_made)

    # ==========================================
    # 4. FINAL METRICS
    # ==========================================
    if len(precision_scores) == 0:
        print("No structural/macro claims were made by the model!")
        return

    mean_precision = np.mean(precision_scores) * 100
    
    print("\n" + "="*45)
    print("CHAIN-OF-THOUGHT PRECISION METRICS")
    print("="*45)
    print(f"Total Claims Made (Micro + Macro): {total_claims_made}")
    print(f"Total Hallucinated Claims:         {total_false_claims}")
    print(f"Attribute Precision (P_attr):      {mean_precision:.2f}%")
    print("-" * 45)
    print("REGIONAL CLAIM TRACKING (OCCLUSION ANALYSIS)")
    print("-" * 45)
    print(f"Eye-Related Claims:                {total_eye_claims}")
    print(f"Nose-Related Claims:               {total_nose_claims}")
    print(f"Jaw-Related Claims:                {total_jaw_claims}")
    print("="*45)
    print("Note: A P_attr of 100% means every single feature the model mentioned was factually correct.")

if __name__ == "__main__":
    evaluate_faithfulness()