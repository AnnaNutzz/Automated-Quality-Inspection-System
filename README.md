# Task 2: Automated Quality Inspection System for Manufacturing

An automated computer vision solution for detecting and classifying defects in manufactured items (PCB inspection prototype).

## Overview

[Demo Link](https://drive.google.com/file/d/1eqIso6UIYoXBtQ_vk1usWo7H4VK-k-qP/view?usp=sharing)

or

[here](/task-2.mp4)

This system analyzes images of manufactured products to:

- Detect and localize defect regions (bounding boxes)
- Classify defect types with confidence scores
- Output (x, y) pixel coordinates of defect centers
- Provide severity assessment for each defect

## Defect Types Detected

| Defect Type           | Description               | Severity |
| --------------------- | ------------------------- | -------- |
| **Scratch**           | Linear surface damage     | Medium   |
| **Missing Component** | Empty pad/socket area     | High     |
| **Misalignment**      | Component placement error | Medium   |
| **Discoloration**     | Color anomaly             | Low      |
| **Crack**             | Structural damage         | Critical |
| **Contamination**     | Foreign particles         | Low      |

## Project Structure

```
Task 2/
├── quality_inspector.py    # Main inspection script
├── generate_samples.py     # Generate sample images
├── requirements.txt        # Dependencies
├── README.md              # This file
└── sample_images/
    ├── defective/         # Images with defects
    ├── non_defective/     # Clean images
    └── annotations.json   # Ground truth annotations
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Sample Images

```bash
python generate_samples.py
```

Creates synthetic PCB images with various defects.

### 2. Analyze an Image

```bash
# Basic analysis
python quality_inspector.py --image sample_images/defective/defective_001.jpg

# With visualization output
python quality_inspector.py --image sample_images/defective/defective_001.jpg --output result.jpg

# JSON output
python quality_inspector.py --image sample_images/defective/defective_001.jpg --json
```

## Output Format

```json
{
  "image_path": "sample_images/defective/defective_001.jpg",
  "image_size": { "width": 640, "height": 480 },
  "is_defective": true,
  "defect_count": 2,
  "defects": [
    {
      "type": "scratch",
      "center": { "x": 320, "y": 240 },
      "bounding_box": { "x": 280, "y": 220, "width": 80, "height": 40 },
      "confidence": 0.87,
      "severity": "medium"
    }
  ],
  "overall_quality": "WARNING - High severity defects present"
}
```

## Detection Methods

| Defect             | Detection Technique                             |
| ------------------ | ----------------------------------------------- |
| Scratches          | Canny edge detection + contour analysis         |
| Discoloration      | HSV color space anomaly detection               |
| Missing Components | Blob detection on inverted image                |
| Contamination      | Adaptive thresholding + small contour detection |
| Cracks             | Morphological gradient + skeletonization        |

## Sample Images

The repository includes annotated sample images:

- **Defective**: PCB images with synthetic defects
- **Non-defective**: Clean PCB images

All annotations are in `sample_images/annotations.json`.

## Platform Compatibility

- Compatible with x86_64 and ARM platforms
- Tested on Windows 10/11, Ubuntu 20.04+, macOS

## Dependencies

- Python 3.8+
- OpenCV
- NumPy

## License

MIT License
