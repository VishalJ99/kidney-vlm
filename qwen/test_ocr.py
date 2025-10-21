#!/usr/bin/env python3
"""
Test script for Qwen OCR pipeline.
This script tests the OCR functionality on a sample image.
"""
import argparse
import sys
from pathlib import Path

def check_dependencies():
    """Check if all required dependencies are installed."""
    missing = []

    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  - CUDA available: {torch.cuda.device_count()} GPU(s)")
            for i in range(torch.cuda.device_count()):
                print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("  - WARNING: CUDA not available, will use CPU (very slow)")
    except ImportError:
        missing.append("torch")

    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except ImportError:
        missing.append("transformers")

    try:
        import PIL
        print(f"✓ Pillow {PIL.__version__}")
    except ImportError:
        missing.append("Pillow")

    try:
        import matplotlib
        print(f"✓ Matplotlib {matplotlib.__version__}")
    except ImportError:
        missing.append("matplotlib")

    try:
        import bitsandbytes
        print(f"✓ BitsAndBytes")
    except ImportError:
        print("⚠ BitsAndBytes not installed (required for 4-bit quantization)")
        missing.append("bitsandbytes")

    try:
        import qwen_vl_utils
        print(f"✓ qwen_vl_utils")
    except ImportError:
        print("⚠ qwen_vl_utils not installed")
        missing.append("qwen-vl-utils")

    if missing:
        print(f"\n❌ Missing dependencies: {', '.join(missing)}")
        print("\nTo install missing dependencies:")
        print(f"  pip install {' '.join(missing)}")
        return False

    print("\n✓ All dependencies installed!")
    return True

def perform_ocr(image_path, model, processor, custom_prompt="", temperature=0.1, max_new_tokens=512):
    """
    Perform OCR on an image using the loaded Qwen model.
    """
    import torch
    from qwen_vl_utils import process_vision_info

    # Default prompt if none provided
    if not custom_prompt or custom_prompt.strip() == "":
        prompt = """Please extract all text visible in this image.
Focus on patient ID, stain type, and any other relevant information on this WSI label.
Provide the extracted text in a clear, structured format."""
    else:
        prompt = custom_prompt

    # Prepare messages for the model
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": str(image_path),
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # Prepare inputs
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    # Generate response
    print("\n🔄 Generating OCR output...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=temperature > 0,
        )

    # Trim generated tokens to only new content
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    # Decode output
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return output_text

def visualize_ocr_result(image_path, ocr_text, save_path=None):
    """Display image and OCR results side-by-side."""
    from PIL import Image
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    # Load image
    img = Image.open(image_path)

    # Create figure with custom gridspec
    fig = plt.figure(figsize=(16, 6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1])

    # Plot image
    ax1 = plt.subplot(gs[0])
    ax1.imshow(img)
    ax1.axis('off')
    ax1.set_title(f'Input Image\n{Path(image_path).name}', fontsize=12, fontweight='bold')

    # Plot OCR text
    ax2 = plt.subplot(gs[1])
    ax2.axis('off')
    ax2.set_title('OCR Output', fontsize=12, fontweight='bold')

    # Display text with proper formatting
    ax2.text(0.05, 0.95, ocr_text,
             transform=ax2.transAxes,
             fontsize=10,
             verticalalignment='top',
             horizontalalignment='left',
             wrap=True,
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n💾 Saved visualization to: {save_path}")
    else:
        plt.savefig('ocr_result.png', dpi=150, bbox_inches='tight')
        print(f"\n💾 Saved visualization to: ocr_result.png")

    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Test Qwen OCR pipeline")
    parser.add_argument("--image", default="test_images/test_label.png",
                       help="Path to test image")
    parser.add_argument("--model", default="7B", choices=["7B", "30B"],
                       help="Model size to use")
    parser.add_argument("--prompt", default="", help="Custom prompt")
    parser.add_argument("--skip-deps-check", action="store_true",
                       help="Skip dependency check")
    parser.add_argument("--output", default="test_ocr_result.png",
                       help="Output visualization path")

    args = parser.parse_args()

    print("=" * 80)
    print("QWEN OCR PIPELINE TEST")
    print("=" * 80)

    # Check dependencies
    if not args.skip_deps_check:
        print("\n📦 Checking dependencies...")
        if not check_dependencies():
            print("\n❌ Please install missing dependencies first.")
            print("Run: pip install -r requirements.txt")
            return 1

    # Check if image exists
    if not Path(args.image).exists():
        print(f"\n❌ Image not found: {args.image}")
        print("\nTip: Create a test image first:")
        print("  cd test_images")
        print("  python create_test_image.py")
        return 1

    print(f"\n📸 Test image: {args.image}")

    # Load model
    print(f"\n🤖 Loading {args.model} model...")
    print("⚠️  This may take several minutes on first run (downloading model)...")

    try:
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

        MODEL_CONFIGS = {
            "7B": {
                "name": "Qwen/Qwen2.5-VL-7B-Instruct",
                "min_pixels": 256*28*28,
                "max_pixels": 1280*28*28,
            },
            "30B": {
                "name": "Qwen/Qwen3-VL-30B-A3B-Instruct",
                "min_pixels": 256*28*28,
                "max_pixels": 1280*28*28,
            }
        }

        config = MODEL_CONFIGS[args.model]
        print(f"   Model: {config['name']}")

        # Configure 4-bit quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        # Load model
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            config["name"],
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # Load processor
        processor = AutoProcessor.from_pretrained(
            config["name"],
            min_pixels=config["min_pixels"],
            max_pixels=config["max_pixels"],
            trust_remote_code=True,
        )

        print("✓ Model loaded successfully!")

        # Run OCR
        print(f"\n🔍 Running OCR on {args.image}...")
        ocr_result = perform_ocr(args.image, model, processor, custom_prompt=args.prompt)

        # Display results
        print("\n" + "=" * 80)
        print("OCR EXTRACTED TEXT:")
        print("=" * 80)
        print(ocr_result)
        print("=" * 80)

        # Save visualization
        visualize_ocr_result(args.image, ocr_result, save_path=args.output)

        print("\n✅ OCR test completed successfully!")
        return 0

    except Exception as e:
        print(f"\n❌ Error during OCR: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
