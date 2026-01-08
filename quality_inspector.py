"""
Automated Quality Inspection System for Manufacturing

Detects and classifies defects in manufactured items (PCB inspection).
Outputs defect locations, types, confidence scores, and severity assessment.
"""

import os
import cv2
import numpy as np
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from enum import Enum


class DefectType(Enum):
    """Types of defects that can be detected"""
    SCRATCH = "scratch"
    MISSING_COMPONENT = "missing_component"
    MISALIGNMENT = "misalignment"
    DISCOLORATION = "discoloration"
    CRACK = "crack"
    CONTAMINATION = "contamination"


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
    
    Uses a combination of traditional CV techniques and deep learning
    for robust defect detection on manufactured items.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the quality inspector.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or self._default_config()
        self.model = None
        self._load_model()
    
    def _default_config(self) -> Dict:
        """Default configuration"""
        return {
            "min_defect_area": 100,  # Minimum contour area
            "max_defect_area": 50000,  # Maximum contour area
            "confidence_threshold": 0.5,
            "blur_kernel": 5,
            "canny_low": 50,
            "canny_high": 150,
            "morphology_kernel": 3
        }
    
    def _load_model(self):
        """Load or initialize detection model"""
        # For this implementation, we use traditional CV + heuristics
        # Can be extended with a trained CNN model
        pass
    
    def analyze_image(self, image_path: str) -> Dict:
        """
        Analyze an image for defects.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing analysis results
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        original = image.copy()
        height, width = image.shape[:2]
        
        # Detect defects
        defects = self._detect_defects(image)
        
        # Generate output
        result = {
            "image_path": image_path,
            "image_size": {"width": width, "height": height},
            "is_defective": len(defects) > 0,
            "defect_count": len(defects),
            "defects": [d.to_dict() for d in defects],
            "overall_quality": self._assess_overall_quality(defects)
        }
        
        return result
    
    def _detect_defects(self, image: np.ndarray) -> List[Defect]:
        """
        Detect defects in the image using multiple techniques.
        
        Args:
            image: Input image (BGR)
            
        Returns:
            List of detected defects
        """
        defects = []
        
        # Convert to different color spaces
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 1. Detect scratches using edge detection
        scratches = self._detect_scratches(gray)
        defects.extend(scratches)
        
        # 2. Detect discoloration using color analysis
        discolorations = self._detect_discoloration(hsv, image)
        defects.extend(discolorations)
        
        # 3. Detect missing components using template matching / blob detection
        missing = self._detect_missing_components(gray)
        defects.extend(missing)
        
        # 4. Detect contamination using thresholding
        contamination = self._detect_contamination(gray, image)
        defects.extend(contamination)
        
        # 5. Detect cracks using morphological operations
        cracks = self._detect_cracks(gray)
        defects.extend(cracks)
        
        return defects
    
    def _detect_scratches(self, gray: np.ndarray) -> List[Defect]:
        """Detect scratch defects using edge detection"""
        defects = []
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (self.config["blur_kernel"],) * 2, 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, self.config["canny_low"], self.config["canny_high"])
        
        # Morphological operations to connect edges
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.config["min_defect_area"] < area < self.config["max_defect_area"]:
                # Check if contour is elongated (scratch-like)
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
                
                if aspect_ratio > 3:  # Elongated shape = likely scratch
                    cx, cy = x + w // 2, y + h // 2
                    confidence = min(0.9, 0.5 + (aspect_ratio - 3) * 0.1)
                    severity = self._calculate_severity(area, gray.shape)
                    
                    defects.append(Defect(
                        defect_type=DefectType.SCRATCH,
                        x=cx, y=cy, width=w, height=h,
                        confidence=confidence,
                        severity=severity
                    ))
        
        return defects
    
    def _detect_discoloration(self, hsv: np.ndarray, original: np.ndarray) -> List[Defect]:
        """Detect discoloration using color analysis"""
        defects = []
        
        # Calculate mean color
        mean_hue = np.mean(hsv[:, :, 0])
        mean_sat = np.mean(hsv[:, :, 1])
        
        # Find regions with significantly different color
        hue_diff = np.abs(hsv[:, :, 0].astype(float) - mean_hue)
        sat_diff = np.abs(hsv[:, :, 1].astype(float) - mean_sat)
        
        # Threshold for anomalies
        anomaly_mask = ((hue_diff > 30) | (sat_diff > 50)).astype(np.uint8) * 255
        
        # Clean up mask
        kernel = np.ones((5, 5), np.uint8)
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, kernel)
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.config["min_defect_area"] < area < self.config["max_defect_area"]:
                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + w // 2, y + h // 2
                
                confidence = min(0.85, 0.4 + area / 5000)
                severity = self._calculate_severity(area, hsv.shape)
                
                defects.append(Defect(
                    defect_type=DefectType.DISCOLORATION,
                    x=cx, y=cy, width=w, height=h,
                    confidence=confidence,
                    severity=severity
                ))
        
        return defects
    
    def _detect_missing_components(self, gray: np.ndarray) -> List[Defect]:
        """Detect missing components using blob detection"""
        defects = []
        
        # Setup blob detector
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea = True
        params.minArea = 200
        params.maxArea = 10000
        params.filterByCircularity = False
        params.filterByConvexity = False
        params.filterByInertia = False
        
        detector = cv2.SimpleBlobDetector_create(params)
        
        # Invert image to detect dark spots (missing components often leave dark areas)
        inverted = cv2.bitwise_not(gray)
        keypoints = detector.detect(inverted)
        
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            size = int(kp.size)
            
            # Check if this looks like a missing component area
            roi = gray[max(0, y-size):min(gray.shape[0], y+size),
                      max(0, x-size):min(gray.shape[1], x+size)]
            
            if roi.size > 0:
                variance = np.var(roi)
                if variance < 500:  # Low variance = uniform dark area = possibly missing
                    confidence = min(0.8, 0.5 + (500 - variance) / 1000)
                    
                    defects.append(Defect(
                        defect_type=DefectType.MISSING_COMPONENT,
                        x=x, y=y, width=size*2, height=size*2,
                        confidence=confidence,
                        severity=Severity.HIGH  # Missing components are usually high severity
                    ))
        
        return defects
    
    def _detect_contamination(self, gray: np.ndarray, original: np.ndarray) -> List[Defect]:
        """Detect contamination (foreign particles) using thresholding"""
        defects = []
        
        # Adaptive thresholding to find anomalies
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Find small contours (contamination particles)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 50 < area < 500:  # Small particles
                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + w // 2, y + h // 2
                
                # Check color - contamination often has different color
                roi = original[y:y+h, x:x+w]
                if roi.size > 0:
                    color_std = np.std(roi)
                    if color_std > 30:  # High color variance = likely contamination
                        confidence = min(0.75, 0.4 + color_std / 100)
                        
                        defects.append(Defect(
                            defect_type=DefectType.CONTAMINATION,
                            x=cx, y=cy, width=w, height=h,
                            confidence=confidence,
                            severity=Severity.LOW
                        ))
        
        return defects[:5]  # Limit contamination detections
    
    def _detect_cracks(self, gray: np.ndarray) -> List[Defect]:
        """Detect cracks using morphological operations"""
        defects = []
        
        # Apply morphological gradient
        kernel = np.ones((3, 3), np.uint8)
        gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
        
        # Threshold
        _, thresh = cv2.threshold(gradient, 30, 255, cv2.THRESH_BINARY)
        
        # Skeletonize to find thin lines (cracks)
        skeleton = cv2.ximgproc.thinning(thresh) if hasattr(cv2, 'ximgproc') else thresh
        
        # Find contours
        contours, _ = cv2.findContours(skeleton, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            arc_length = cv2.arcLength(contour, False)
            
            if arc_length > 50 and area < 1000:  # Long, thin = crack
                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + w // 2, y + h // 2
                
                confidence = min(0.85, 0.5 + arc_length / 200)
                
                defects.append(Defect(
                    defect_type=DefectType.CRACK,
                    x=cx, y=cy, width=w, height=h,
                    confidence=confidence,
                    severity=Severity.CRITICAL  # Cracks are critical
                ))
        
        return defects
    
    def _calculate_severity(self, area: float, image_shape: Tuple) -> Severity:
        """Calculate severity based on defect size relative to image"""
        image_area = image_shape[0] * image_shape[1]
        ratio = area / image_area
        
        if ratio < 0.001:
            return Severity.LOW
        elif ratio < 0.005:
            return Severity.MEDIUM
        elif ratio < 0.02:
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
        elif high_count > 2:
            return "FAIL - Multiple high severity defects"
        elif high_count > 0:
            return "WARNING - High severity defects present"
        elif len(defects) > 5:
            return "WARNING - Multiple defects detected"
        else:
            return "PASS - Minor defects only"
    
    def visualize_results(self, image_path: str, results: Dict, output_path: str = None):
        """
        Visualize detection results on the image.
        
        Args:
            image_path: Path to original image
            results: Detection results dictionary
            output_path: Optional path to save visualization
        """
        image = cv2.imread(image_path)
        
        # Color map for defect types
        colors = {
            "scratch": (0, 255, 255),      # Yellow
            "missing_component": (0, 0, 255),  # Red
            "misalignment": (255, 0, 255),  # Magenta
            "discoloration": (255, 165, 0),  # Orange
            "crack": (0, 0, 255),           # Red
            "contamination": (128, 128, 128)  # Gray
        }
        
        for defect in results["defects"]:
            bbox = defect["bounding_box"]
            x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
            center = defect["center"]
            
            color = colors.get(defect["type"], (0, 255, 0))
            
            # Draw bounding box
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            
            # Draw center point
            cv2.circle(image, (center["x"], center["y"]), 5, color, -1)
            
            # Draw label
            label = f"{defect['type']}: {defect['confidence']:.2f} ({defect['severity']})"
            cv2.putText(image, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw overall quality
        quality = results["overall_quality"]
        color = (0, 255, 0) if "PASS" in quality else (0, 0, 255)
        cv2.putText(image, quality, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        if output_path:
            cv2.imwrite(output_path, image)
        
        return image


def main():
    """Main function demonstrating the quality inspection system"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Automated Quality Inspection System')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output', type=str, default=None, help='Path to save visualization')
    parser.add_argument('--json', action='store_true', help='Output results as JSON')
    
    args = parser.parse_args()
    
    # Initialize inspector
    inspector = QualityInspector()
    
    # Analyze image
    print(f"\nAnalyzing: {args.image}")
    print("=" * 50)
    
    results = inspector.analyze_image(args.image)
    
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
                print(f"   Confidence: {defect['confidence']:.2%}")
                print(f"   Severity: {defect['severity']}")
    
    # Save visualization if requested
    if args.output:
        inspector.visualize_results(args.image, results, args.output)
        print(f"\nVisualization saved to: {args.output}")


if __name__ == "__main__":
    main()
