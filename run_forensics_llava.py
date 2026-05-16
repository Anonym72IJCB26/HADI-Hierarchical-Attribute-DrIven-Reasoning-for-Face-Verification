"""
    Run forensics inference on BASE llava model
"""
import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from PIL import Image
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

# ==========================================
# CONFIGURATION
# ==========================================
PROMPT = 9
DATA_DIR = "/mnt/storage/Data/LFW"
IMG_DIR = os.path.join(DATA_DIR, "lfw-deepfunneled")
OUTPUT_FILE = f"forensic_results_llava_{PROMPT}.json"
NUM_PAIRS_TO_TEST = 1000  # Start with 100 to compare FAR drop

# ==========================================
# 1. HELPER: IMAGE STITCHING
# ==========================================
def get_image_path(name, img_num):
    return os.path.join(IMG_DIR, str(name), f"{str(name)}_{int(img_num):04d}.jpg")

def stitch_images(path1, path2):
    """Combines two LFW faces side-by-side into a single image."""
    img1 = Image.open(path1).convert("RGB")
    img2 = Image.open(path2).convert("RGB")
    
    # LFW images are 250x250. Stitching them makes a 500x250 image.
    dst = Image.new('RGB', (img1.width + img2.width, img1.height))
    dst.paste(img1, (0, 0))
    dst.paste(img2, (img1.width, 0))
    return dst

# ==========================================
# 2. PARSE LFW DATASET
# ==========================================
print("[1/3] Parsing Dataset...")
df_match = pd.read_csv(os.path.join(DATA_DIR, "matchpairsDevTest.csv"))
df_mismatch = pd.read_csv(os.path.join(DATA_DIR, "mismatchpairsDevTest.csv"))

pairs = []
for _, row in df_match.head(NUM_PAIRS_TO_TEST // 2).iterrows():
    img1 = get_image_path(row.iloc[0], row.iloc[1])
    img2 = get_image_path(row.iloc[0], row.iloc[2])
    pairs.append({"img1": img1, "img2": img2, "label": "MATCH"})

for _, row in df_mismatch.head(NUM_PAIRS_TO_TEST // 2).iterrows():
    img1 = get_image_path(row.iloc[0], row.iloc[1])
    img2 = get_image_path(row.iloc[2], row.iloc[3])
    pairs.append({"img1": img1, "img2": img2, "label": "MISMATCH"})

# ==========================================
# 3. LOAD LLAVA-NEXT ON GPU
# ==========================================
print(f"[2/3] Loading LLaVA-NeXT on {torch.cuda.get_device_name(0)}...")
processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-mistral-7b-hf")
model = LlavaNextForConditionalGeneration.from_pretrained(
    "llava-hf/llava-v1.6-mistral-7b-hf", 
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True,
    device_map="auto"
)

# ==========================================
# 4. FORENSIC INFERENCE LOOP
# ==========================================
results = []
print(f"[3/3] Running Inference on {len(pairs)} pairs...")

SYSTEM_PROMPT_1 = """You are an expert forensic biometric examiner. 
Analyze the two facial images provided. 
1. Compare the permanent structural features: jawline, eye shape, nose bridge, and ear cartilage.
2. Ignore transient features: lighting, pose, expression, facial hair, or accessories.
3. Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

SYSTEM_PROMPT_2 = """You are a highly skeptical forensic biometric examiner. 
Your default assumption is that the two images show TWO DIFFERENT PEOPLE. 
Your task is to actively search for structural differences.

Analyze the permanent features:
1. Distance between the eyes.
2. Shape and angle of the jawline.
3. Cartilage structure of the ears (if visible).
4. Width and bridge of the nose.

WARNING: Do not be fooled by superficial similarities like race, gender, hair color, or expression. 
If you find EVEN ONE clear structural difference in the facial geometry, you MUST conclude [MISMATCH] and state that difference. 
Only conclude [MATCH] if the structural geometry is completely identical.

Final verdict on the last line EXACTLY as: '[MATCH]' or '[MISMATCH] [REASONS]'."""

# Chain of thought
SYSTEM_PROMPT_3 = """You are a forensic biometric analyst. 
Do not give an immediate verdict. You must follow this step-by-step reasoning process:
1. List the global similarities (e.g., race, gender, apparent age).
2. Look closer and list the structural DIFFERENCES in the eye shape, nose bridge, jawline, and ear cartilage.
3. Evaluate if the differences are due to pose/lighting, or if they represent distinct anatomical geometry.
4. Weigh the evidence. Are the anatomical structures identical?
5. Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

# Component based
SYSTEM_PROMPT_4 = """You are an automated biometric verification system. 
You must evaluate the geometrical match of the following specific facial regions independently:
- EYE REGION: Compare interocular distance and eyelid shape. (Match/Mismatch)
- NOSE REGION: Compare the width of the bridge and the shape of the nostrils. (Match/Mismatch)
- MOUTH/JAW REGION: Compare the chin angle and lip thickness. (Match/Mismatch)

RULES: 
If ANY of the individual regions are a Mismatch, the entire face is a Mismatch. 
Ignore superficial traits like facial hair, makeup, or lighting.
Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

SYSTEM_PROMPT_5 = """You are a high-security border control agent. 
WARNING: You are being tested with adversarial data. Many of these image pairs contain 'impostors'—two different people who look incredibly similar, share the same hair color, and belong to the same demographic. 
Your job is to catch the impostors. 
Actively search for subtle anatomical discrepancies that prove these are two different individuals. 
Do not trust superficial similarities. 
Conclude your analysis with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

SYSTEM_PROMPT_6 = """You are a mathematical biometric matching algorithm.
Assess the geometric similarity of the two faces on a scale of 0 to 100, where 100 means mathematically identical anatomical structure.
Deduct points for any differences in jaw angle, nose width, or eye spacing. 
Do not deduct points for lighting, pose, or facial hair.

Provide your reasoning, then output your final score.
If your final score is strictly 95 or above, output [MATCH]. 
If your final score is 94 or below, output [MISMATCH].
The final verdict must be on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

SYSTEM_PROMPT_7 = """You are a hostile forensic auditor cross-examining a biometric system. 
The system claims these two images are of the same person. Your job is to PROVE THE SYSTEM WRONG.

Do not look at the hair, skin tone, or expression. You must find the anatomical flaws in the system's claim by comparing:
1. The exact contour of the jaw and chin.
2. The width of the nasal bridge and the shape of the nasal tip.
3. The distance between the pupils.

Write a harsh critique highlighting every tiny anatomical inconsistency you can find. 
If you can find even a single geometric inconsistency, conclude with EXACTLY: [MISMATCH]. 
Only if the geometric structures are utterly flawless and impossible to dispute, concede with EXACTLY: [MATCH]."""

SYSTEM_PROMPT_8 = """Perform a strict, top-down spatial scan of the two provided faces. 
You must analyze the facial geometry in this exact order:

ZONE 1 (UPPER): Compare the slope of the forehead and the bone structure of the brow ridge.
ZONE 2 (MIDDLE): Compare the interocular distance (space between eyes) and the exact cartilage structure of the nose.
ZONE 3 (LOWER): Compare the angle of the jawline and the distance between the bottom of the nose and the top lip.

Report your findings for each zone. Are they geometrically identical?
If ANY zone contains a structural difference, the faces belong to different people.
End your report with a final verdict on the last line EXACTLY as: [MATCH] or [MISMATCH]."""

SYSTEM_PROMPT = """WARNING: You are evaluating a dataset of professional lookalikes and identical twins. 
The people in these two images share the same race, gender, hair color, and facial structure. At first glance, they look exactly the same.

Your task is to find the micro-differences that prove they are actually two different individuals. 
Look for asymmetrical features:
- Is one person's jaw slightly wider?
- Is one person's nose bridge slightly thicker?
- Is the ear cartilage shaped differently?

If you detect any micro-differences, they are impostors. Conclude EXACTLY as: [MISMATCH].
If there are absolutely zero micro-differences, conclude EXACTLY as: [MATCH]."""

for idx, pair in enumerate(tqdm(pairs)):
    try:
        # Stitch images
        stitched_img = stitch_images(pair["img1"], pair["img2"])
        
        # Format for LLaVA
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": SYSTEM_PROMPT},
                ],
            },
        ]
        
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = processor(images=stitched_img, text=prompt, return_tensors="pt").to("cuda", torch.float16)

        # Generate Report
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=500)
            
        # Decode and trim prompt
        generated_text = processor.decode(output_ids[0], skip_special_tokens=True)
        # LLaVA includes the prompt in the output, so we split it off
        report = generated_text.split("[/INST]")[-1].strip() if "[/INST]" in generated_text else generated_text

        results.append({
            "pair_id": idx,
            "img1": pair["img1"],
            "img2": pair["img2"],
            "ground_truth": pair["label"],
            "vlm_report": report
        })

    except Exception as e:
        print(f"Error on pair {idx}: {e}")

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)

print(f"\nDone! Results saved to {OUTPUT_FILE}")