# Qwen Vision-Language OCR for WSI Labels

This module provides easy-to-use Jupyter notebooks for performing OCR on Whole Slide Image (WSI) label stickers using state-of-the-art Qwen vision-language models.

## Features

- **Multiple Model Sizes**: Support for both 7B and 30B parameter models
- **Efficient Quantization**: 4-bit quantization using BitsAndBytes for memory efficiency
- **Multi-GPU Support**: Automatic distribution across available GPUs (tested on 2x RTX 5000 32GB)
- **Customizable Prompts**: Flexible prompt engineering for structured data extraction
- **Visual Comparison**: Side-by-side visualization of input images and OCR results
- **Batch Processing**: Process multiple images in one run
- **Easy to Use**: Simple API with sensible defaults

## Models

### Qwen2.5-VL-7B-Instruct
- **Parameters**: 7 billion
- **Quantization**: 4-bit (NF4)
- **Memory**: ~5-6 GB VRAM
- **Speed**: Fast inference
- **Use case**: Quick OCR tasks, real-time processing

### Qwen3-VL-30B-A3B-Instruct
- **Parameters**: 30 billion
- **Quantization**: 4-bit (NF4)
- **Memory**: ~18-20 GB VRAM
- **Speed**: Slower but more accurate
- **Use case**: Complex labels, higher accuracy requirements

## Hardware Requirements

- **Minimum**: 1x GPU with 8GB VRAM (for 7B model)
- **Recommended**: 2x GPU with 32GB VRAM each (for both models)
- **Tested on**: 2x NVIDIA RTX 5000 (32GB VRAM each)

## Installation

### 1. Create a Conda Environment

```bash
conda create -n qwen-ocr python=3.10
conda activate qwen-ocr
```

### 2. Install PyTorch with CUDA Support

```bash
# For CUDA 11.8
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# For CUDA 12.1
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
```

### 3. Install Dependencies

```bash
cd qwen
pip install -r requirements.txt
```

### 4. Install Transformers from Source (for latest Qwen3 support)

```bash
pip install git+https://github.com/huggingface/transformers
```

### 5. Launch Jupyter

```bash
jupyter notebook
```

## Quick Start

### Basic Usage

```python
from qwen_ocr import perform_ocr, visualize_ocr_result

# Path to your WSI label image
image_path = "/path/to/wsi_label.png"

# Perform OCR
ocr_result = perform_ocr(image_path)

# Visualize results
visualize_ocr_result(image_path, ocr_result)
```

### Custom Prompt Example

```python
custom_prompt = """
Extract the following from this WSI label:
1. Patient ID
2. Stain type
3. Slide number
4. Date

Format as a structured list.
"""

ocr_result = perform_ocr(image_path, custom_prompt=custom_prompt)
visualize_ocr_result(image_path, ocr_result)
```

### Batch Processing

```python
from qwen_ocr import batch_ocr

# Process all PNG images in a directory
results = batch_ocr(
    image_dir="/path/to/labels",
    output_json="ocr_results.json",
    file_pattern="*.png"
)
```

## Notebook Structure

The `qwen_ocr_notebook.ipynb` contains:

1. **Setup and Dependencies**: Environment check and imports
2. **Model Configuration**: Select between 7B and 30B models
3. **Model Loading**: Load model with 4-bit quantization
4. **OCR Functions**: Core OCR inference functionality
5. **Visualization**: Side-by-side image and text display
6. **Usage Examples**:
   - Basic OCR with default prompt
   - Custom prompt examples
   - Batch processing
   - Interactive mode
   - Model comparison (7B vs 30B)
7. **Memory Management**: GPU memory monitoring utilities

## Configuration Options

### Model Selection

```python
MODEL_CHOICE = "7B"  # or "30B"
```

### Inference Parameters

```python
perform_ocr(
    image_path="image.png",
    custom_prompt="",           # Custom prompt or empty for default
    temperature=0.1,            # Lower = more deterministic
    top_p=0.9,                  # Nucleus sampling
    max_new_tokens=512          # Maximum output length
)
```

### Image Processing

```python
# Minimum and maximum pixels for image processing
min_pixels = 256 * 28 * 28    # ~200K pixels
max_pixels = 1280 * 28 * 28   # ~1M pixels
```

## Expected Performance

### 7B Model (4-bit quantization)
- **Load time**: ~30-60 seconds
- **Inference time**: ~2-5 seconds per image
- **VRAM usage**: ~5-6 GB
- **Accuracy**: Good for clear labels

### 30B Model (4-bit quantization)
- **Load time**: ~60-120 seconds
- **Inference time**: ~5-15 seconds per image
- **VRAM usage**: ~18-20 GB
- **Accuracy**: Excellent for complex/degraded labels

## Troubleshooting

### Out of Memory (OOM) Error

If you encounter OOM errors:

1. **Use smaller model**: Start with 7B model
2. **Reduce image size**: Lower `max_pixels` parameter
3. **Clear GPU cache**:
   ```python
   clear_gpu_memory()
   ```
4. **Close other GPU processes**: Check with `nvidia-smi`

### Model Loading Errors

If models fail to load:

1. **Update transformers**:
   ```bash
   pip install --upgrade git+https://github.com/huggingface/transformers
   ```

2. **Check CUDA version**:
   ```python
   import torch
   print(torch.cuda.is_available())
   print(torch.version.cuda)
   ```

3. **Verify HuggingFace access**: Some models require authentication:
   ```bash
   huggingface-cli login
   ```

### Slow Inference

To improve speed:

1. **Install flash-attention**:
   ```bash
   pip install flash-attn --no-build-isolation
   ```

2. **Use smaller images**: Reduce input image resolution

3. **Lower temperature**: Use `temperature=0` for greedy decoding

## Example Prompts

### Basic OCR
```
Extract all visible text from this image.
```

### Structured Extraction
```
Extract from this WSI label:
- Patient ID
- Stain type (H&E, PAS, etc.)
- Slide number
- Any dates or timestamps
- Additional notes

Format as key-value pairs.
```

### JSON Output
```
Extract information from this label and format as JSON:
{
  "patient_id": "",
  "stain": "",
  "slide_number": "",
  "date": "",
  "additional_info": ""
}
```

## Output Examples

### Default Prompt Output
```
Patient ID: 12345-ABC
Stain: H&E
Slide: 1 of 3
Date: 2024-10-15
Notes: Kidney biopsy, cortex
```

### Structured Output
```
EXTRACTED INFORMATION:
1. Patient ID: 12345-ABC
2. Stain type: Hematoxylin and Eosin (H&E)
3. Slide number: 1/3
4. Date: October 15, 2024
5. Additional text:
   - Tissue: Kidney biopsy
   - Region: Cortex
   - Institution: Medical Center XYZ
```

## File Structure

```
qwen/
├── qwen_ocr_notebook.ipynb    # Main Jupyter notebook
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Citation

If you use these models in your research, please cite:

```bibtex
@article{qwen2vl,
  title={Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution},
  author={Wang, Peng and Bai, Shuai and Tan, Sinan and Wang, Shijie and Bai, Zhihao and Yang, Keqin and Chen, Gang and Liu, Jialin and others},
  journal={arXiv preprint arXiv:2409.12191},
  year={2024}
}

@article{qwen3vl,
  title={Qwen3-VL Technical Report},
  author={Qwen Team},
  journal={arXiv preprint arXiv:2502.13923},
  year={2025}
}
```

## License

This code is provided as-is for research purposes. Please check the individual model licenses on HuggingFace:
- [Qwen2.5-VL License](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [Qwen3-VL License](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)

## Support

For issues or questions:
1. Check this README and troubleshooting section
2. Review the notebook comments and examples
3. Consult the [Qwen documentation](https://github.com/QwenLM)
4. Open an issue in the repository
