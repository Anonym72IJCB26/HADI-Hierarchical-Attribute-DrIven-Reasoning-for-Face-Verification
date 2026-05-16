# """
#     Analyze, print out the results, plot the confusion matrix,
#     and generate qualitative visualization figures for the paper.
# """
# import os
# import json
# import textwrap
# import numpy as np
# import seaborn as sns
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix
# from PIL import Image
# 
# # ==========================================
# # CONFIGURATION
# # ==========================================
# EXPERIMENT_FOLDER = "experiments/5"
# RESULTS_FILE = EXPERIMENT_FOLDER + "/forensic_results_lfw_3epochs.json"
# # RESULTS_FILE = EXPERIMENT_FOLDER + "/arcface_results_lfw_CLEAN.json"
# OUTPUT_DIR = EXPERIMENT_FOLDER + "/qualitative_results"
# 
# # ---> NEW: Set how many examples you want to generate per category
# NUM_EXAMPLES_PER_CASE = 5 
# 
# # Create output directory for the generated image grids
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# 
# print("Loading VLM Forensic Results...")
# try:
#     with open(RESULTS_FILE, "r") as f:
#         results = json.load(f)
# except FileNotFoundError:
#     print(f"Error: Could not find {RESULTS_FILE}. Did the full run finish?")
#     exit()
# 
# # Initialize Counters
# tp = 0  
# tn = 0  
# fp = 0  # False Positive -> FALSE ACCEPT
# fn = 0  # False Negative -> FALSE REJECT
# failed_parsing = 0 
# 
# y_true = []
# y_pred = []
# 
# # ---> CHANGED: Now using lists to capture multiple examples
# example_cases = {
#     "True_Positive": [],
#     "True_Negative": [],
#     "False_Positive_(FAR)": [],
#     "False_Negative_(FRR)": []
# }
# 
# print("Scoring Reports...")
# for res in results:
#     truth = res["ground_truth"]
#     report = res["vlm_report"].upper()
#     
#     if "[MATCH]" in report and "[MISMATCH]" not in report:
#         prediction = "MATCH"
#     elif "[MISMATCH]" in report:
#         prediction = "MISMATCH"
#     else:
#         failed_parsing += 1
#         continue
# 
#     y_true.append(truth)
#     y_pred.append(prediction)
# 
#     # ---> CHANGED: Append to list until we hit the requested number of examples
#     if truth == "MATCH" and prediction == "MATCH":
#         tp += 1
#         if len(example_cases["True_Positive"]) < NUM_EXAMPLES_PER_CASE: 
#             example_cases["True_Positive"].append(res)
#             
#     elif truth == "MISMATCH" and prediction == "MISMATCH":
#         tn += 1
#         if len(example_cases["True_Negative"]) < NUM_EXAMPLES_PER_CASE: 
#             example_cases["True_Negative"].append(res)
#             
#     elif truth == "MISMATCH" and prediction == "MATCH":
#         fp += 1
#         if len(example_cases["False_Positive_(FAR)"]) < NUM_EXAMPLES_PER_CASE: 
#             example_cases["False_Positive_(FAR)"].append(res)
#             
#     elif truth == "MATCH" and prediction == "MISMATCH":
#         fn += 1
#         if len(example_cases["False_Negative_(FRR)"]) < NUM_EXAMPLES_PER_CASE: 
#             example_cases["False_Negative_(FRR)"].append(res)
# 
# # ==========================================
# # METRICS CALCULATION
# # ==========================================
# total_valid = tp + tn + fp + fn
# 
# if total_valid == 0:
#     print("No valid parses found. Check your VLM output format.")
#     exit()
# 
# accuracy = (tp + tn) / total_valid
# tar = tp / (tp + fn) if (tp + fn) > 0 else 0  
# far = fp / (fp + tn) if (fp + tn) > 0 else 0  
# precision = tp / (tp + fp) if (tp + fp) > 0 else 0
# 
# print("\n" + "="*40)
# print("🎯 BIOMETRIC EVALUATION METRICS")
# print("="*40)
# print(f"Total Pairs Evaluated : {len(results)}")
# print(f"Successfully Parsed   : {total_valid}")
# print(f"Instruction Failures  : {failed_parsing}")
# print("-" * 40)
# print(f"Accuracy              : {accuracy * 100:.2f}%")
# print(f"True Accept Rate (TAR): {tar * 100:.2f}%")
# print(f"False Accept Rate(FAR): {far * 100:.2f}%")
# print(f"Precision             : {precision * 100:.2f}%")
# print("="*40)
# 
# # ==========================================
# # 1. GENERATE CONFUSION MATRIX
# # ==========================================
# print("\nGenerating Confusion Matrix...")
# labels = ["MATCH", "MISMATCH"]
# cm = confusion_matrix(y_true, y_pred, labels=labels)
# 
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
# plt.title('VLM Zero-Shot Biometric Verification')
# plt.ylabel('Ground Truth')
# plt.xlabel('VLM Prediction')
# plt.tight_layout()
# plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300) 
# 
# # ==========================================
# # 2. GENERATE QUALITATIVE VISUALIZATIONS
# # ==========================================
# print("Generating Qualitative Example Figures...")
# 
# # ---> CHANGED: Added 'index' parameter to save unique filenames
# def plot_qualitative_result(res_dict, case_name, index):
#     img1_path = res_dict["img1"]
#     img2_path = res_dict["img2"]
#     truth = res_dict["ground_truth"]
#     full_report = res_dict["vlm_report"]
# 
#     pred = "MATCH" if "[MATCH]" in full_report.upper() else "MISMATCH"
#     title_color = "darkgreen" if truth == pred else "darkred"
# 
#     fig, axes = plt.subplots(1, 2, figsize=(8, 4))
#     
#     try:
#         axes[0].imshow(Image.open(img1_path))
#         axes[1].imshow(Image.open(img2_path))
#     except Exception as e:
#         print(f"Could not load images for {case_name}_{index}: {e}")
#         plt.close()
#         return
# 
#     axes[0].axis('off')
#     axes[1].axis('off')
# 
#     fig.suptitle(f"Scenario: {case_name.replace('_', ' ')} (Example {index})\nTruth: {truth} | VLM Pred: {pred}", 
#                  color=title_color, fontsize=14, weight='bold')
# 
#     wrapped_text = textwrap.fill(full_report, width=80)
#     
#     fig.text(0.5, -0.05, f"VLM Generated Report:\n{'-'*60}\n{wrapped_text}", 
#              ha='center', va='top', fontsize=11, family='monospace',
#              bbox=dict(facecolor='#f4f4f4', alpha=1.0, edgecolor='black', boxstyle='round,pad=0.5'))
# 
#     plt.tight_layout()
#     # ---> CHANGED: Save path now includes the index
#     save_path = os.path.join(OUTPUT_DIR, f"qualitative_{case_name}_{index}.png")
#     
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
# 
# # ---> CHANGED: Nested loop to iterate through the lists
# for case_name, res_list in example_cases.items():
#     for index, res_dict in enumerate(res_list, start=1):
#         plot_qualitative_result(res_dict, case_name, index)
# 
# print(f"Done! Check the '{OUTPUT_DIR}' folder for the {NUM_EXAMPLES_PER_CASE * 4} images and confusion matrix.")

"""
    Analyze, print out the results, plot the confusion matrix,
    and generate qualitative visualization figures for the paper.
"""
import os
import io
import json
import re
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# CONFIGURATION
# ==========================================
EXPERIMENT_FOLDER = "experiments/facellm_comparison"
# RESULTS_FILE = EXPERIMENT_FOLDER + "/forensic_results_pubfig_BASELINE.json"
RESULTS_FILE = EXPERIMENT_FOLDER + "/facellm_forensic_results_pubfig.json"
OUTPUT_DIR = EXPERIMENT_FOLDER + "/qualitative_results"
NUM_EXAMPLES_PER_CASE = 5 

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# RICH-TEXT DICTIONARY & PARSER
# ==========================================
# We use \b (word boundaries) to ensure we don't accidentally match substrings.
TARGET_ATTRIBUTES = {
    # --- Micro Attributes ---
    "High_Cheekbones": [r"high cheekbones", r"high cheekbone", r"prominent cheekbone"],
    "Pointy_Nose": [r"a pointy nose", r"pointy nose", r"sharp nose"],
    "Big_Nose": [r"a large nose", r"big nose", r"large nose", r"broad nose"],
    "Chubby": [r"a chubby facial structure", r"chubby", r"round face", r"wide jawline"],
    "Double_Chin": [r"a double chin", r"double chin", r"heavy lower jaw"],
    "Oval_Face": [r"an oval face shape", r"oval face", r"elongated face"],
    "Narrow_Eyes": [r"narrow eyes", r"squint", r"small eyes", r"thin eyes"],
    
    # --- Transient Noise (For Visualization) ---
    "Bags_Under_Eyes": [r"bags under the eyes", r"bags under eyes", r"eye bags"],
    
    # --- Macro Attributes (Positive) ---
    "Male": [r"\bmale\b", r"\bman\b", r"\bgentleman\b", r"\bboy\b", r"\bguy\b"],
    "Young": [r"\byoung\b", r"\byounger\b", r"\byouth\b"],
    "Pale_Skin": [r"pale skin", r"fair skin", r"light skin"],
    
    # --- Macro Attributes (Inverse) ---
    "Female": [r"\bfemale\b", r"\bwoman\b", r"\blady\b", r"\bgirl\b"],
    "Older": [r"\bolder\b", r"\bold\b", r"\belderly\b"],
    "Bright_Skin": [r"bright skin", r"dark skin", r"darker skin"]
}

def parse_claims_to_segments(text, attributes_dict):
    text_lower = text.lower()
    intervals = []
    
    for attr, synonyms in attributes_dict.items():
        for syn in synonyms:
            for match in re.finditer(syn, text_lower):
                intervals.append((match.start(), match.end()))
                
    intervals.sort(key=lambda x: x[0])
    merged = []
    for interval in intervals:
        if not merged or merged[-1][1] < interval[0]:
            merged.append(interval)
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], interval[1]))
            
    segments = []
    last_idx = 0
    for start, end in merged:
        if start > last_idx:
            segments.append((text[last_idx:start], "black"))
        segments.append((text[start:end], "red")) # Highlight claims in RED
        last_idx = end
        
    if last_idx < len(text):
        segments.append((text[last_idx:], "black"))
        
    return segments

def draw_rich_text(draw, xy, text_segments, font, max_width, line_spacing=10):
    x_start, y_start = xy
    x, y = x_start, y_start

    try:
        space_width = draw.textlength(" ", font=font)
        left, top, right, bottom = font.getbbox("Ay")
        line_height = bottom - top + line_spacing
    except AttributeError:
        space_width = font.getsize(" ")[0]
        line_height = font.getsize("Ay")[1] + line_spacing

    for text_chunk, color in text_segments:
        lines = text_chunk.split('\n')
        
        for line_idx, line in enumerate(lines):
            if line_idx > 0:
                x = x_start
                y += line_height
                
            words = line.split(' ')
            for i, word in enumerate(words):
                if word: # Only draw if it's a real word
                    try:
                        word_width = draw.textlength(word, font=font)
                    except AttributeError:
                        word_width = font.getsize(word)[0]
                    
                    if x + word_width > x_start + max_width and x != x_start:
                        x = x_start
                        y += line_height
                        
                    draw.text((x, y), word, font=font, fill=color)
                    x += word_width
                
                # ALWAYS add space_width if we split on a space, preventing word collapse
                if i < len(words) - 1:
                    x += space_width
                    
    return y + line_height

# ==========================================
# DATA LOADING & SCORING
# ==========================================
print("Loading VLM Forensic Results...")
try:
    with open(RESULTS_FILE, "r") as f:
        results = json.load(f)
except FileNotFoundError:
    print(f"Error: Could not find {RESULTS_FILE}.")
    exit()

tp, tn, fp, fn, failed_parsing = 0, 0, 0, 0, 0
y_true, y_pred = [], []

example_cases = {
    "True_Positive": [], "True_Negative": [],
    "False_Positive_(FAR)": [], "False_Negative_(FRR)": []
}

print("Scoring Reports...")
for res in results:
    truth = res["ground_truth"]
    report = res["vlm_report"].upper()
    
    if "[MATCH]" in report and "[MISMATCH]" not in report:
        prediction = "MATCH"
    elif "[MISMATCH]" in report:
        prediction = "MISMATCH"
    else:
        failed_parsing += 1
        continue

    y_true.append(truth)
    y_pred.append(prediction)

    if truth == "MATCH" and prediction == "MATCH":
        tp += 1
        if len(example_cases["True_Positive"]) < NUM_EXAMPLES_PER_CASE: 
            example_cases["True_Positive"].append(res)
    elif truth == "MISMATCH" and prediction == "MISMATCH":
        tn += 1
        if len(example_cases["True_Negative"]) < NUM_EXAMPLES_PER_CASE: 
            example_cases["True_Negative"].append(res)
    elif truth == "MISMATCH" and prediction == "MATCH":
        fp += 1
        if len(example_cases["False_Positive_(FAR)"]) < NUM_EXAMPLES_PER_CASE: 
            example_cases["False_Positive_(FAR)"].append(res)
    elif truth == "MATCH" and prediction == "MISMATCH":
        fn += 1
        if len(example_cases["False_Negative_(FRR)"]) < NUM_EXAMPLES_PER_CASE: 
            example_cases["False_Negative_(FRR)"].append(res)

# ==========================================
# METRICS CALCULATION
# ==========================================
total_valid = tp + tn + fp + fn

if total_valid == 0:
    print("No valid parses found. Check your VLM output format.")
    exit()

accuracy = (tp + tn) / total_valid
tar = tp / (tp + fn) if (tp + fn) > 0 else 0  
far = fp / (fp + tn) if (fp + tn) > 0 else 0  
precision = tp / (tp + fp) if (tp + fp) > 0 else 0

print("\n" + "="*40)
print("🎯 BIOMETRIC EVALUATION METRICS")
print("="*40)
print(f"Total Pairs Evaluated : {len(results)}")
print(f"Successfully Parsed   : {total_valid}")
print(f"Instruction Failures  : {failed_parsing}")
print("-" * 40)
print(f"Accuracy              : {accuracy * 100:.2f}%")
print(f"True Accept Rate (TAR): {tar * 100:.2f}%")
print(f"False Accept Rate(FAR): {far * 100:.2f}%")
print(f"Precision             : {precision * 100:.2f}%")
print("="*40)

# ==========================================
# GENERATE CONFUSION MATRIX
# ==========================================
print("\nGenerating Confusion Matrix...")
labels = ["MATCH", "MISMATCH"]
cm = confusion_matrix(y_true, y_pred, labels=labels)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title('VLM Zero-Shot Biometric Verification')
plt.ylabel('Ground Truth')
plt.xlabel('VLM Prediction')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=300)
plt.close()

# ==========================================
# GENERATE QUALITATIVE VISUALIZATIONS
# ==========================================
print("Generating Qualitative Example Figures with Highlighted Claims...")

font_choices = ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf", "FreeSans.ttf"]
font = None
for f_name in font_choices:
    try:
        font = ImageFont.truetype(f_name, 36)
        title_font = ImageFont.truetype(f_name, 40)
        break
    except IOError:
        continue
if font is None:
    print("Warning: Could not find system TTF font. Text will appear small.")
    font = ImageFont.load_default()

def plot_qualitative_result(res_dict, case_name, index):
    img1_path = res_dict["img1"]
    img2_path = res_dict["img2"]
    truth = res_dict["ground_truth"]
    full_report = res_dict["vlm_report"]

    pred = "MATCH" if "[MATCH]" in full_report.upper() else "MISMATCH"
    title_color = "darkgreen" if truth == pred else "darkred"

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    try:
        axes[0].imshow(Image.open(img1_path))
        axes[1].imshow(Image.open(img2_path))
    except Exception as e:
        print(f"Could not load images for {case_name}_{index}: {e}")
        plt.close()
        return

    axes[0].axis('off')
    axes[1].axis('off')
    fig.suptitle(f"Scenario: {case_name.replace('_', ' ')} (Example {index})\nTruth: {truth} | VLM Pred: {pred}", 
                 color=title_color, fontsize=14, weight='bold')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    top_img = Image.open(buf).convert('RGB')
    width, top_height = top_img.size

    formatted_report = f"VLM Generated Report:\n{'-'*65}\n{full_report}"
    # ---> Updated to use TARGET_ATTRIBUTES
    segments = parse_claims_to_segments(formatted_report, TARGET_ATTRIBUTES)

    dummy_img = Image.new('RGB', (width, 2000), color='white')
    dummy_draw = ImageDraw.Draw(dummy_img)
    text_end_y = draw_rich_text(dummy_draw, (100, 50), segments, font, max_width=width-200)

    text_height = text_end_y + 50
    text_img = Image.new('RGB', (width, text_height), color='white')
    draw = ImageDraw.Draw(text_img)

    draw.rounded_rectangle([50, 20, width-50, text_height-20], radius=15, fill="#f4f4f4", outline="black", width=3)
    draw_rich_text(draw, (100, 50), segments, font, max_width=width-200)

    final_img = Image.new('RGB', (width, top_height + text_height), color='white')
    final_img.paste(top_img, (0, 0))
    final_img.paste(text_img, (0, top_height))

    save_path = os.path.join(OUTPUT_DIR, f"qualitative_{case_name}_{index}.png")
    final_img.save(save_path)

for case_name, res_list in example_cases.items():
    for index, res_dict in enumerate(res_list, start=1):
        plot_qualitative_result(res_dict, case_name, index)

print(f"Done! Check the '{OUTPUT_DIR}' folder.")