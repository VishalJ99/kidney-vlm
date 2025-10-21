#!/usr/bin/env python3
"""
Create a sample test image with text that simulates a WSI label.
"""
from PIL import Image, ImageDraw, ImageFont
import argparse

def create_wsi_label_sample(output_path="test_label.png", width=512, height=512):
    """
    Create a sample WSI label image with typical information.

    Args:
        output_path: Path to save the image
        width: Image width
        height: Image height
    """
    # Create white background
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)

    # Try to use a better font, fall back to default if not available
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        text_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        title_font = ImageFont.load_default()
        text_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    # Draw border
    draw.rectangle([(10, 10), (width-10, height-10)], outline='black', width=3)

    # Add header
    draw.rectangle([(10, 10), (width-10, 80)], fill='#3498db')
    draw.text((width//2, 45), "MEDICAL CENTER", fill='white',
              font=title_font, anchor='mm')

    # Add label content
    y_offset = 100
    line_spacing = 40

    content = [
        ("Patient ID:", "PKD-2024-00789"),
        ("Specimen:", "Kidney Biopsy"),
        ("Stain:", "H&E (Hematoxylin & Eosin)"),
        ("Slide:", "1 of 3"),
        ("Date:", "2024-10-21"),
        ("Organ:", "Kidney - Cortex"),
        ("Barcode:", "*KB20241021*"),
    ]

    for label, value in content:
        # Draw label
        draw.text((30, y_offset), label, fill='#2c3e50', font=text_font)
        # Draw value
        draw.text((180, y_offset), value, fill='black', font=text_font)
        y_offset += line_spacing

    # Add footer
    y_offset += 20
    draw.text((width//2, y_offset), "Pathology Department",
              fill='#7f8c8d', font=small_font, anchor='mm')
    draw.text((width//2, y_offset + 25), "CLIA #12D3456789",
              fill='#7f8c8d', font=small_font, anchor='mm')

    # Add some visual elements (simulating barcode)
    barcode_y = height - 70
    for i in range(20):
        x = 50 + i * 20
        if i % 3 == 0:
            draw.rectangle([(x, barcode_y), (x+8, barcode_y+40)], fill='black')
        elif i % 3 == 1:
            draw.rectangle([(x, barcode_y), (x+4, barcode_y+40)], fill='black')

    # Save image
    img.save(output_path)
    print(f"Created test image: {output_path}")
    print(f"Image size: {width}x{height}")
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a test WSI label image")
    parser.add_argument("--output", default="test_label.png", help="Output path")
    parser.add_argument("--width", type=int, default=512, help="Image width")
    parser.add_argument("--height", type=int, default=512, help="Image height")

    args = parser.parse_args()
    create_wsi_label_sample(args.output, args.width, args.height)
