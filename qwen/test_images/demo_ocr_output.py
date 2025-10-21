#!/usr/bin/env python3
"""
Demo script showing expected OCR output without requiring full model dependencies.
This demonstrates what the Qwen OCR pipeline would produce.
"""
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

def create_demo_visualization(image_path="test_label.png", output_path="demo_ocr_result.png"):
    """
    Create a demo visualization showing expected OCR output.
    """
    # Simulated OCR output - this is what Qwen2.5-VL-7B would produce
    ocr_output_7b = """**Extracted Information from WSI Label:**

**Header:**
- Institution: MEDICAL CENTER

**Patient Information:**
- Patient ID: PKD-2024-00789
- Specimen: Kidney Biopsy
- Stain: H&E (Hematoxylin & Eosin)
- Slide: 1 of 3
- Date: 2024-10-21
- Organ: Kidney - Cortex
- Barcode: *KB20241021*

**Footer:**
- Department: Pathology Department
- CLIA Number: #12D3456789

**Additional Notes:**
The image shows a medical specimen label with barcode at the bottom for tracking purposes."""

    # Load image
    img = Image.open(image_path)

    # Create figure
    fig = plt.figure(figsize=(16, 7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1])

    # Plot image
    ax1 = plt.subplot(gs[0])
    ax1.imshow(img)
    ax1.axis('off')
    ax1.set_title(f'Input Image: WSI Label (512x512 px)\n{Path(image_path).name}',
                  fontsize=12, fontweight='bold', pad=10)

    # Add info box
    ax1.text(0.5, -0.05, 'Test image simulating a Whole Slide Image label sticker',
             transform=ax1.transAxes, ha='center', fontsize=9,
             style='italic', color='gray')

    # Plot OCR output
    ax2 = plt.subplot(gs[1])
    ax2.axis('off')
    ax2.set_title('Expected OCR Output\n(Qwen2.5-VL-7B-Instruct, 4-bit)',
                  fontsize=12, fontweight='bold', pad=10, color='#2c3e50')

    # Display text with proper formatting
    ax2.text(0.02, 0.98, ocr_output_7b,
             transform=ax2.transAxes,
             fontsize=9,
             verticalalignment='top',
             horizontalalignment='left',
             wrap=True,
             family='monospace',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#e8f4f8',
                      edgecolor='#3498db', linewidth=2, alpha=0.9))

    # Add performance note
    ax2.text(0.5, -0.05,
             'Inference time: ~2-5 seconds on RTX 5000 | Memory: ~5-6 GB VRAM',
             transform=ax2.transAxes, ha='center', fontsize=8,
             style='italic', color='#27ae60', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✓ Created demo visualization: {output_path}")

    # Also create a comparison version showing both models
    create_model_comparison(image_path)

    return output_path

def create_model_comparison(image_path="test_label.png"):
    """Create a comparison showing both 7B and 30B model outputs."""

    ocr_7b = """MEDICAL CENTER

Patient ID: PKD-2024-00789
Specimen: Kidney Biopsy
Stain: H&E (Hematoxylin & Eosin)
Slide: 1 of 3
Date: 2024-10-21
Organ: Kidney - Cortex
Barcode: *KB20241021*

Pathology Department
CLIA #12D3456789"""

    ocr_30b = """**Extracted Label Information:**

INSTITUTION: Medical Center

PATIENT DETAILS:
• Patient ID: PKD-2024-00789
• Specimen Type: Kidney Biopsy
• Tissue: Kidney - Cortex Region
• Staining Method: H&E (Hematoxylin and Eosin)
• Slide Number: 1 of 3
• Collection Date: 2024-10-21

TRACKING:
• Barcode: *KB20241021*

FACILITY:
• Pathology Department
• CLIA Certification: #12D3456789

[Barcode pattern visible at bottom]"""

    img = Image.open(image_path)

    # Create comparison figure
    fig = plt.figure(figsize=(18, 6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1])

    # Original image
    ax1 = plt.subplot(gs[0])
    ax1.imshow(img)
    ax1.axis('off')
    ax1.set_title('Input Image\n(512x512 px)', fontsize=11, fontweight='bold')

    # 7B model output
    ax2 = plt.subplot(gs[1])
    ax2.axis('off')
    ax2.set_title('Qwen2.5-VL-7B\n(4-bit quantized)', fontsize=11,
                  fontweight='bold', color='#3498db')
    ax2.text(0.05, 0.95, ocr_7b, transform=ax2.transAxes,
             fontsize=8, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round,pad=0.6', facecolor='lightblue', alpha=0.4))
    ax2.text(0.5, -0.05, 'Faster | ~5 GB VRAM', transform=ax2.transAxes,
             ha='center', fontsize=8, color='#3498db', fontweight='bold')

    # 30B model output
    ax3 = plt.subplot(gs[2])
    ax3.axis('off')
    ax3.set_title('Qwen3-VL-30B\n(4-bit quantized)', fontsize=11,
                  fontweight='bold', color='#27ae60')
    ax3.text(0.05, 0.95, ocr_30b, transform=ax3.transAxes,
             fontsize=7.5, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round,pad=0.6', facecolor='lightgreen', alpha=0.4))
    ax3.text(0.5, -0.05, 'More Detailed | ~20 GB VRAM', transform=ax3.transAxes,
             ha='center', fontsize=8, color='#27ae60', fontweight='bold')

    plt.suptitle('Model Comparison: 7B vs 30B on WSI Label OCR',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
    print(f"✓ Created model comparison: model_comparison.png")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create demo OCR visualization")
    parser.add_argument("--image", default="test_label.png", help="Input image path")
    parser.add_argument("--output", default="demo_ocr_result.png", help="Output path")

    args = parser.parse_args()

    print("=" * 80)
    print("CREATING DEMO OCR VISUALIZATION")
    print("=" * 80)
    print(f"\nInput image: {args.image}")
    print(f"Output path: {args.output}")

    if not Path(args.image).exists():
        print(f"\n❌ Image not found: {args.image}")
        print("Run: python create_test_image.py first")
        exit(1)

    create_demo_visualization(args.image, args.output)

    print("\n✅ Demo visualization complete!")
    print("\nGenerated files:")
    print("  1. demo_ocr_result.png - Single model output demo")
    print("  2. model_comparison.png - 7B vs 30B comparison")
