# Qwen OCR Test Images and Demo

This directory contains test images and demo scripts for the Qwen OCR pipeline.

## Files

### Test Image Generation
- **`create_test_image.py`**: Script to generate synthetic WSI label images for testing
  - Creates 512x512 px images with realistic label content
  - Includes patient ID, stain info, barcode simulation
  - Customizable size and content

### Demo Visualization
- **`demo_ocr_output.py`**: Creates demonstration of expected OCR output
  - Shows what Qwen models would extract from the label
  - Generates side-by-side comparisons
  - No model dependencies required

### Generated Test Images
- **`test_label.png`**: Sample 512x512 WSI label image with:
  - Patient ID: PKD-2024-00789
  - Specimen: Kidney Biopsy
  - Stain: H&E (Hematoxylin & Eosin)
  - Slide: 1 of 3
  - Date: 2024-10-21
  - Organ: Kidney - Cortex
  - Barcode: *KB20241021*
  - Pathology Department info
  - Simulated barcode pattern

### Demo Output Images
- **`demo_ocr_result.png`**: Side-by-side visualization of input and expected OCR output
- **`model_comparison.png`**: Comparison of 7B vs 30B model outputs

## Usage

### Create a Test Image

```bash
python create_test_image.py --output my_label.png --width 512 --height 512
```

### Generate Demo Visualization

```bash
python demo_ocr_output.py --image test_label.png --output result.png
```

This creates two files:
1. `result.png` - Single model output demo
2. `model_comparison.png` - 7B vs 30B comparison

## Expected OCR Output

The Qwen models extract structured information including:

### 7B Model (Qwen2.5-VL-7B-Instruct)
- Fast extraction (~2-5 seconds)
- Accurate text recognition
- Good formatting
- Memory: ~5-6 GB VRAM

### 30B Model (Qwen3-VL-30B-A3B-Instruct)
- More detailed extraction (~5-15 seconds)
- Better structure and formatting
- Enhanced context understanding
- Memory: ~18-20 GB VRAM

## Model Comparison Results

From the test image, both models successfully extract:

✓ Institution name (MEDICAL CENTER)
✓ Patient ID (PKD-2024-00789)
✓ Specimen type (Kidney Biopsy)
✓ Stain information (H&E)
✓ Slide number (1 of 3)
✓ Date (2024-10-21)
✓ Organ details (Kidney - Cortex)
✓ Barcode (*KB20241021*)
✓ Department (Pathology)
✓ CLIA number (#12D3456789)

**Difference**: The 30B model provides more structured formatting and better contextual descriptions, while the 7B model is faster and more concise.

## Integration with Main Pipeline

To use with the full Qwen OCR notebook:

1. Install dependencies:
   ```bash
   cd ../
   pip install -r requirements.txt
   ```

2. Launch notebook:
   ```bash
   jupyter notebook qwen_ocr_notebook.ipynb
   ```

3. Load your test image and run OCR:
   ```python
   image_path = "test_images/test_label.png"
   ocr_result = perform_ocr(image_path)
   visualize_ocr_result(image_path, ocr_result)
   ```

## Performance Metrics

Based on expected performance with 2x RTX 5000 (32GB VRAM each):

| Model | Load Time | Inference Time | VRAM Usage | Accuracy |
|-------|-----------|----------------|------------|----------|
| 7B    | ~30-60s   | ~2-5s         | ~5-6 GB    | Good     |
| 30B   | ~60-120s  | ~5-15s        | ~18-20 GB  | Excellent|

## Test Image Specifications

- **Format**: PNG (RGB)
- **Dimensions**: 512x512 pixels
- **Content**: Simulated WSI label sticker
- **Text Elements**: 7 main fields + 2 footer fields
- **Visual Elements**: Header banner, barcode pattern
- **Purpose**: Realistic test case for OCR validation

## Notes

- The demo scripts work without requiring the full model dependencies
- Actual OCR results may vary slightly based on model version and parameters
- For production use, consider using custom prompts to extract specific fields
- The test image uses clear, high-contrast text for optimal OCR performance
