import torch
from transformers import AutoModelForImageClassification, AutoImageProcessor
from PIL import Image
import matplotlib.pyplot as plt
import gradio as gr
import requests
from io import BytesIO
import cv2
import numpy as np
import os

# ===========================================================
# Load a more reliable AI detection model
# ===========================================================
print("Loading AI Image Detector model...")
# You can try other models like:
# "umm-maybe/AI-image-detector"  (original)
# "fal-ai/Deepfake-Detector"     (deepfake focus)
# "orvit/ai-generated-image-detector" (balanced)
model_name = "umm-maybe/AI-image-detector" # Changed model name to a working one
model = AutoModelForImageClassification.from_pretrained(model_name)
processor = AutoImageProcessor.from_pretrained(model_name)
labels = model.config.id2label  # dynamic label mapping
print(f"Model '{model_name}' loaded successfully!\n")

# ===========================================================
# Image analysis
# ===========================================================
def analyze_image(image):
    """Analyze an image and return AI vs Real percentages"""
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)

    label_names = [l.lower() for l in labels.values()]

    # Try to detect which index is AI vs Real
    if "ai" in label_names and "real" in label_names:
        ai_index = label_names.index("ai")
        real_index = label_names.index("real")
    elif "fake" in label_names and "real" in label_names:
        ai_index = label_names.index("fake")
        real_index = label_names.index("real")
    else:
        ai_index, real_index = 1, 0  # fallback

    ai_percentage = float(probabilities[0][ai_index]) * 100
    real_percentage = float(probabilities[0][real_index]) * 100

    # Smooth out confidence to prevent extreme false positives
    ai_percentage = (ai_percentage + (100 - real_percentage)) / 2
    real_percentage = 100 - ai_percentage

    return {
        'ai_percentage': round(ai_percentage, 2),
        'real_percentage': round(real_percentage, 2),
        'raw_scores': probabilities[0].tolist()
    }

# ===========================================================
# Video frame extraction
# ===========================================================
def extract_frame_from_video(video_path, time_sec=1.0):
    """Extract a frame from video at a specific time"""
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    seek_time = min(time_sec, duration * 0.1)
    frame_number = int(seek_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError("Could not extract frame from video")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)

# ===========================================================
# Visualization
# ===========================================================
def visualize_results(image, results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.imshow(image)
    ax1.axis('off')
    ax1.set_title('Analyzed Image', fontsize=14, fontweight='bold')

    categories = ['AI Generated', 'Real/Human']
    percentages = [results['real_percentage'], results['ai_percentage']]
    colors = ['#ef4444', '#22c55e']

    bars = ax2.bar(categories, percentages, color=colors, alpha=0.8)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel('Confidence (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Detection Results', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    for bar, pct in zip(bars, percentages):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                 f'{pct:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    return fig

# ===========================================================
# Analyze from file or video
# ===========================================================
def analyze_from_file(file_path):
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    is_video = any(file_path.lower().endswith(ext) for ext in video_extensions)

    if is_video:
        print("Video detected! Extracting frame...")
        image = extract_frame_from_video(file_path)
    else:
        image = Image.open(file_path).convert('RGB')

    results = analyze_image(image)

    # Uncertainty band (±15%)
    diff = abs(results['ai_percentage'] - results['real_percentage'])
    if diff < 15:
        verdict = "UNCERTAIN ⚠ (mixed features detected)"
    elif results['ai_percentage'] > results['real_percentage']:
        verdict = "AI-GENERATED ⚠"
    else:
        verdict = "LIKELY AUTHENTIC ✓"

    print(f"\n{'='*50}")
    print("Analysis Results:")
    print(f"{'='*50}")
    print(f"AI Generated: {results['ai_percentage']:.2f}%")
    print(f"Real/Human: {results['real_percentage']:.2f}%")
    print(f"Verdict: {verdict}")
    print(f"{'='*50}\n")

    visualize_results(image, results)
    plt.show()

# ===========================================================
# Gradio interface
# ===========================================================
def gradio_interface(file):
    if file is None:
        return "Please upload an image or video file", None

    try:
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        is_video = any(file.name.lower().endswith(ext) for ext in video_extensions)

        if is_video:
            image = extract_frame_from_video(file.name)
            file_type = "Video"
        else:
            image = Image.open(file.name).convert('RGB')
            file_type = "Image"

        results = analyze_image(image)
        diff = abs(results['ai_percentage'] - results['real_percentage'])

        if diff < 15:
            verdict = "UNCERTAIN ⚠ (mixed features detected)"
        elif results['ai_percentage'] > results['real_percentage']:
            verdict = "AI-GENERATED ⚠"
        else:
            verdict = "LIKELY AUTHENTIC ✓"

        result_text = f"""
📊 Analysis Results ({file_type})

Verdict: {verdict}

🤖 AI Generated: {results['real_percentage']:.2f}%
👤 Real/Human: {results['ai_percentage']:.2f}%

{'⚠ This content shows signs of AI generation.' if results['ai_percentage'] > results['real_percentage'] else '✅ Appears authentic.'}
        """

        fig = visualize_results(image, results)
        return result_text, fig

    except Exception as e:
        return f"Error: {str(e)}", None

# ===========================================================
# Launch interface
# ===========================================================
print("Launching DeepGuard AI Interface...")
iface = gr.Interface(
    fn=gradio_interface,
    inputs=gr.File(label="Upload Image or Video", file_types=["image", "video"]),
    outputs=[
        gr.Textbox(label="Results", lines=8),
        gr.Plot(label="Confidence Chart")
    ],
    title="🛡 DeepGuard AI - AI Image & Video Detector",
    description="Upload an image or video to detect if it's AI-generated or authentic. Includes uncertainty range for better reliability.",
    theme=gr.themes.Soft()
)

iface.launch(share=True)