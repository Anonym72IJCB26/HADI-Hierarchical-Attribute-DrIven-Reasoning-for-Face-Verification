import os
import json
import re
import numpy as np

# ==========================================
# 1. DEFINE THE BIOMETRIC TAXONOMY
# ==========================================
# Regex patterns for the VLM's text output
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

# Map our internal keys to the EXACT header names in pubfig_attributes.txt
PUBFIG_HEADER_MAP = {
    "High_Cheekbones": "High Cheekbones",
    "Pointy_Nose": "Pointy Nose",
    "Big_Nose": "Big Nose",
    "Chubby": "Chubby",
    "Double_Chin": "Double Chin",
    "Oval_Face": "Oval Face",
    "Narrow_Eyes": "Narrow Eyes",
    "Male": "Male",
    "Young": "Youth", # Mapping young to the "Youth" attribute in PubFig
    "Pale_Skin": "Pale Skin"
}

# Inverse mappings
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
EXPERIMENT_ID = "facellm_comparison" # Update this to your PubFig experiment folder

# Your VLM results JSON
# VLM_RESULTS_FILE = f"experiments/{EXPERIMENT_ID}/forensic_results_pubfig_BASELINE.json"
VLM_RESULTS_FILE = f"experiments/{EXPERIMENT_ID}/facellm_forensic_results_pubfig.json"

# The raw attributes text file downloaded from Columbia University
PUBFIG_ATTR_TXT = "/mnt/storage/Data/PubFig/pubfig_attributes.txt"

def load_pubfig_attributes(filepath):
    """
    Parses the SVM float margins from the txt file.
    Returns a dict mapping 'Person_Name_ImgNum' -> set of positive string attributes.
    """
    print("Parsing PubFig attributes text file...")
    attrs_dict = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    headers = []
    for line in lines:
        line = line.strip()
        if not line: 
            continue
            
        # Extract headers
        if line.startswith("#"):
            if "person" in line and "imagenum" in line:
                # Clean the '#' and split by tabs
                headers = [h.strip() for h in line.lstrip('#').strip().split('\t')]
            continue
            
        # Parse data rows
        parts = line.split('\t')
        if len(parts) < 3 or not headers:
            continue
            
        # Format the key exactly how we format our paths (e.g., Aaron_Eckhart_1)
        person = parts[0].strip().replace(" ", "_").replace("/", "_")
        img_num = parts[1].strip()
        key = f"{person}_{img_num}"
        
        positive_attrs = set()
        
        # Iterate through the float values (starting from index 2)
        for i in range(2, len(parts)):
            try:
                val = float(parts[i])
                # SVM Margin Threshold: > 0 means the attribute is present
                if val > 0.0:
                    positive_attrs.add(headers[i])
            except ValueError:
                pass
                
        attrs_dict[key] = positive_attrs
        
    print(f"Loaded ground truth attributes for {len(attrs_dict)} images.")
    return attrs_dict

def check_attribute_mentioned(text, attribute_key):
    text_lower = text.lower()
    synonyms = TARGET_ATTRIBUTES[attribute_key]
    for syn in synonyms:
        if re.search(syn, text_lower):
            return True
    return False

# ==========================================
# 3. EVALUATION LOOP
# ==========================================
def evaluate_faithfulness():
    # Load VLM Results
    with open(VLM_RESULTS_FILE, 'r') as f:
        results = json.load(f)
        
    # Load PubFig Ground Truth
    gt_attrs = load_pubfig_attributes(PUBFIG_ATTR_TXT)
    
    precision_scores = []
    total_claims_made = 0
    total_false_claims = 0
    
    total_eye_claims = 0
    total_nose_claims = 0
    total_jaw_claims = 0
    
    print(f"\nEvaluating CoT Precision for {len(results)} reports...")

    for item in results:
        report = item.get("vlm_report", "")
        img1_path = item["img1"]
        
        # We only evaluate matches to see if the hallucinated details are real
        if item["ground_truth"] != "MATCH":
            continue
            
        # Extract the key from the path (e.g. ".../Aaron_Eckhart/1.jpg" -> "Aaron_Eckhart_1")
        path_parts = img1_path.replace("\\", "/").split("/")
        person_name = path_parts[-2]
        img_num = path_parts[-1].split(".")[0]
        query_key = f"{person_name}_{img_num}"
            
        # 1. Get the actual attributes (if we have them for this specific image)
        if query_key not in gt_attrs:
            continue # Skip if this image wasn't in the attribute text file
            
        actual_pubfig_attributes = gt_attrs[query_key]
        
        # 2. Extract claims
        claims_made = []
        for attr_key in TARGET_ATTRIBUTES.keys():
            if check_attribute_mentioned(report, attr_key):
                claims_made.append(attr_key)
                
                if attr_key in EYE_ATTRIBUTES:
                    total_eye_claims += 1
                elif attr_key in NOSE_ATTRIBUTES:
                    total_nose_claims += 1
                elif attr_key in JAW_ATTRIBUTES:
                    total_jaw_claims += 1
                
        # 3. Calculate Precision
        if len(claims_made) > 0:
            valid_claims = 0
            for claim in claims_made:
                
                # SPECIAL CASE: Inverse grading
                if claim in INVERSE_LOGIC_MAP:
                    base_logic_key = INVERSE_LOGIC_MAP[claim]
                    pubfig_header_name = PUBFIG_HEADER_MAP[base_logic_key]
                    
                    # Inverse claim is true if the base attribute is NOT present
                    if pubfig_header_name not in actual_pubfig_attributes:
                        valid_claims += 1
                    else:
                        total_false_claims += 1
                
                # STANDARD CASE: Positive grading
                else:
                    pubfig_header_name = PUBFIG_HEADER_MAP[claim]
                    if pubfig_header_name in actual_pubfig_attributes:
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
    print("PUBFIG CHAIN-OF-THOUGHT PRECISION METRICS")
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

if __name__ == "__main__":
    evaluate_faithfulness()