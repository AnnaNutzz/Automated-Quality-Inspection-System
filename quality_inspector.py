"""
Automated Quality Inspection System for Manufacturing

Detects and classifies defects in manufactured items (PCB inspection).
Uses reference-based comparison to detect anomalies.
Outputs defect locations, types, confidence scores, and severity assessment.
"""

import os
import cv2
import numpy as np
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from enum import Enum
from pathlib import Path


class DefectType(Enum):
    """Types of defects that can be detected"""
    STAIN = "stain"
    HAIR = "hair"
    DUST = "dust"
    SCRATCH = "scratch"
    SOLDER_BLOB = "solder_blob"
    CONTAMINATION = "contamination"
    UNKNOWN = "unknown"


class Severity(Enum):
    """Severity levels for defects"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Defect:
    """Represents a detected defect"""
    defect_type: DefectType
    x: int  # Center x coordinate
    y: int  # Center y coordinate
    width: int
    height: int
    confidence: float
    severity: Severity
    
    def to_dict(self) -> Dict:
        return {
            "type": self.defect_type.value,
            "center": {"x": self.x, "y": self.y},
            "bounding_box": {
                "x": self.x - self.width // 2,
                "y": self.y - self.height // 2,
                "width": self.width,
                "height": self.height
            },
            "confidence": round(self.confidence, 3),
            "severity": self.severity.value
        }


class QualityInspector:
    """
    Automated quality inspection system using computer vision.
    
    Uses reference-based comparison to detect defects by comparing
    a test image against a known-good reference image (image.png).
    """
    
    def __init__(self, reference_path: Optional[str] = None, config: Optional[Dict] = None):
        """
        Initialize the quality inspector.
        
        Args:
            reference_path: Path to the reference (clean) image
            config: Optional configuration dictionary
        """
        self.config = config or self._default_config()
        self.reference_path = reference_path
        self.reference_image = None
        self.reference_gray = None
        
        if reference_path and os.path.exists(reference_path):
            self._load_reference(reference_path)
    
    def _default_config(self) -> Dict:
        """Default configuration"""
        return {
            "diff_threshold": 15,
            "min_defect_area": 30,
            "max_defect_area": 10000,
            "blur_kernel": 5,
            "morph_kernel": 3,
            "margin": 10,
        }
    
    def _load_reference(self, path: str):
        """Load reference image"""
        self.reference_image = cv2.imread(path)
        if self.reference_image is not None:
            self.reference_gray = cv2.cvtColor(self.reference_image, cv2.COLOR_BGR2GRAY)
    
    def set_reference(self, reference_path: str):
        """Set or update the reference image"""
        self.reference_path = reference_path
        self._load_reference(reference_path)
    
    def analyze_image(self, image_path: str, reference_path: Optional[str] = None) -> Dict:
        """
        Analyze an image for defects.
        
        Args:
            image_path: Path to the image file
            reference_path: Optional path to reference image (overrides default)
            
        Returns:
            Dictionary containing analysis results
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        height, width = image.shape[:2]
        
        if reference_path:
            self._load_reference(reference_path)
        elif self.reference_image is None:
            self._auto_load_reference(image_path)
        
        defects = self._detect_defects(image)
        
        result = {
            "image_path": image_path,
            "image_size": {"width": width, "height": height},
            "is_defective": len(defects) > 0,
            "defect_count": len(defects),
            "defects": [d.to_dict() for d in defects],
            "overall_quality": self._assess_overall_quality(defects)
        }
        
        return result
    
    def _auto_load_reference(self, image_path: str):
        """Automatically find and load reference image (image.png)"""
        path = Path(image_path)
        possible_refs = [
            path.parent.parent / "non_defective" / "image.png",
            path.parent.parent / "non_defective" / "clean_001.jpg",
            path.parent / "reference.png",
        ]
        
        for ref_path in possible_refs:
            if ref_path.exists():
                self._load_reference(str(ref_path))
                break
    
    def _detect_defects(self, image: np.ndarray) -> List[Defect]:
        """Detect defects by comparing against reference image."""
        defects = []
        height, width = image.shape[:2]
        margin = self.config["margin"]
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if self.reference_image is not None:
            ref_resized = cv2.resize(self.reference_image, (width, height))
            ref_gray = cv2.cvtColor(ref_resized, cv2.COLOR_BGR2GRAY)
            
            diff = cv2.absdiff(gray, ref_gray)
            diff = cv2.GaussianBlur(diff, (self.config["blur_kernel"],) * 2, 0)
            
            _, thresh = cv2.threshold(diff, self.config["diff_threshold"], 255, cv2.THRESH_BINARY)
            
            kernel = np.ones((self.config["morph_kernel"],) * 2, np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # Mask edges and bottom watermark
            thresh[:margin, :] = 0
            thresh[-margin:, :] = 0
            thresh[:, :margin] = 0
            thresh[:, -margin:] = 0
            thresh[-30:, :] = 0
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if self.config["min_defect_area"] < area < self.config["max_defect_area"]:
                    x, y, w, h = cv2.boundingRect(contour)
                    cx, cy = x + w // 2, y + h // 2
                    
                    defect_type, confidence = self._classify_defect(image, ref_resized, contour, x, y, w, h)
                    severity = self._calculate_severity(area, (height, width))
                    
                    defects.append(Defect(
                        defect_type=defect_type,
                        x=cx, y=cy, width=w, height=h,
                        confidence=confidence,
                        severity=severity
                    ))
        else:
            defects = self._detect_anomalies_standalone(image)
        
        return defects
    
    def _classify_defect(self, image: np.ndarray, reference: np.ndarray,
                         contour: np.ndarray, x: int, y: int, w: int, h: int) -> Tuple[DefectType, float]:
        """Classify the type of defect based on its characteristics."""
        roi = image[y:y+h, x:x+w]
        ref_roi = reference[y:y+h, x:x+w]
        
        if roi.size == 0:
            return DefectType.UNKNOWN, 0.5
        
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-6)
        
        mean_color = np.mean(roi, axis=(0, 1))
        
        # Hair: very elongated, thin
        if aspect_ratio > 5 and area < 500:
            return DefectType.HAIR, min(0.9, 0.6 + aspect_ratio * 0.03)
        
        # Scratch: moderately elongated
        if aspect_ratio > 3 and area > 200:
            return DefectType.SCRATCH, min(0.85, 0.6 + aspect_ratio * 0.05)
        
        # Solder blob: circular, bright
        if circularity > 0.6 and mean_color[0] > 150:
            return DefectType.SOLDER_BLOB, min(0.85, 0.5 + circularity * 0.4)
        
        # Stain: large, circular-ish
        if circularity > 0.4 and area > 500:
            if mean_color[2] > mean_color[0]:
                return DefectType.STAIN, min(0.85, 0.5 + circularity * 0.3)
        
        # Dust: small circular particles
        if area < 200 and circularity > 0.5:
            return DefectType.DUST, 0.75
        
        return DefectType.CONTAMINATION, 0.65
    
    def _detect_anomalies_standalone(self, image: np.ndarray) -> List[Defect]:
        """Detect anomalies without a reference image (fallback)."""
        defects = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        diff = cv2.absdiff(gray, blurred)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 100 < area < 5000:
                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + w // 2, y + h // 2
                
                defects.append(Defect(
                    defect_type=DefectType.UNKNOWN,
                    x=cx, y=cy, width=w, height=h,
                    confidence=0.6,
                    severity=self._calculate_severity(area, (height, width))
                ))
        
        return defects
    
    def _calculate_severity(self, area: float, image_shape: Tuple) -> Severity:
        """Calculate severity based on defect size"""
        image_area = image_shape[0] * image_shape[1]
        ratio = area / image_area
        
        if ratio < 0.0005:
            return Severity.LOW
        elif ratio < 0.002:
            return Severity.MEDIUM
        elif ratio < 0.01:
            return Severity.HIGH
        else:
            return Severity.CRITICAL
    
    def _assess_overall_quality(self, defects: List[Defect]) -> str:
        """Assess overall quality based on detected defects"""
        if not defects:
            return "PASS"
        
        critical_count = sum(1 for d in defects if d.severity == Severity.CRITICAL)
        high_count = sum(1 for d in defects if d.severity == Severity.HIGH)
        
        if critical_count > 0:
            return "FAIL - Critical defects found"
        elif high_count > 1:
            return "FAIL - Multiple high severity defects"
        elif high_count > 0:
            return "WARNING - High severity defects present"
        elif len(defects) > 3:
            return "WARNING - Multiple defects detected"
        else:
            return "PASS - Minor defects only"
    
    def visualize_results(self, image_path: str, results: Dict, output_path: str = None):
        """Visualize detection results on the image."""
        image = cv2.imread(image_path)
        
        colors = {
            "stain": (0, 100, 180),
            "hair": (50, 50, 50),
            "dust": (100, 100, 100),
            "scratch": (0, 255, 255),
            "solder_blob": (200, 200, 200),
            "contamination": (0, 165, 255),
            "unknown": (255, 0, 255)
        }
        
        for defect in results["defects"]:
            bbox = defect["bounding_box"]
            x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
            center = defect["center"]
            
            color = colors.get(defect["type"], (0, 255, 0))
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.circle(image, (center["x"], center["y"]), 5, color, -1)
            
            label = f"{defect['type']}: {defect['confidence']:.0%}"
            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        quality = results["overall_quality"]
        color = (0, 255, 0) if "PASS" in quality else (0, 0, 255)
        cv2.putText(image, quality, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        if output_path:
            cv2.imwrite(output_path, image)
        
        return image


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Automated Quality Inspection System')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--reference', type=str, default=None, help='Path to reference image (image.png)')
    parser.add_argument('--output', type=str, default=None, help='Path to save visualization')
    parser.add_argument('--json', action='store_true', help='Output results as JSON')
    
    args = parser.parse_args()
    
    inspector = QualityInspector(reference_path=args.reference)
    
    print(f"\nAnalyzing: {args.image}")
    print("=" * 50)
    
    results = inspector.analyze_image(args.image, args.reference)
    
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"Image Size: {results['image_size']['width']}x{results['image_size']['height']}")
        print(f"Is Defective: {results['is_defective']}")
        print(f"Defect Count: {results['defect_count']}")
        print(f"Overall Quality: {results['overall_quality']}")
        
        if results['defects']:
            print("\nDetected Defects:")
            print("-" * 40)
            for i, defect in enumerate(results['defects'], 1):
                print(f"\n{i}. Type: {defect['type']}")
                print(f"   Center: ({defect['center']['x']}, {defect['center']['y']})")
                print(f"   Confidence: {defect['confidence']:.0%}")
                print(f"   Severity: {defect['severity']}")
    
    if args.output:
        inspector.visualize_results(args.image, results, args.output)
        print(f"\nVisualization saved to: {args.output}")


if __name__ == "__main__":
    main()
