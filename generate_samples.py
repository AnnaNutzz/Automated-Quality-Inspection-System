"""
Generate sample defective and non-defective images for testing.
Creates synthetic PCB-like images with various defect types.
"""

import cv2
import numpy as np
import os
import json
from pathlib import Path


def create_pcb_background(width=640, height=480):
    """Create a synthetic PCB-like background"""
    # Green PCB base color
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = [40, 80, 40]  # Dark green (BGR)
    
    # Add some texture
    noise = np.random.randint(-10, 10, (height, width, 3), dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add circuit traces (copper lines)
    for _ in range(20):
        pt1 = (np.random.randint(0, width), np.random.randint(0, height))
        pt2 = (np.random.randint(0, width), np.random.randint(0, height))
        cv2.line(image, pt1, pt2, (50, 120, 100), 2)
    
    # Add component pads
    for _ in range(30):
        x = np.random.randint(50, width - 50)
        y = np.random.randint(50, height - 50)
        cv2.rectangle(image, (x-10, y-10), (x+10, y+10), (80, 80, 80), -1)
    
    # Add some chips/components
    for _ in range(5):
        x = np.random.randint(100, width - 100)
        y = np.random.randint(100, height - 100)
        w = np.random.randint(40, 80)
        h = np.random.randint(20, 40)
        cv2.rectangle(image, (x, y), (x+w, y+h), (30, 30, 30), -1)
        # Add pins
        for i in range(0, w, 8):
            cv2.rectangle(image, (x+i, y-5), (x+i+4, y), (150, 150, 150), -1)
            cv2.rectangle(image, (x+i, y+h), (x+i+4, y+h+5), (150, 150, 150), -1)
    
    return image


def add_scratch(image, annotations):
    """Add a scratch defect"""
    height, width = image.shape[:2]
    
    # Random scratch position and angle
    start_x = np.random.randint(50, width - 50)
    start_y = np.random.randint(50, height - 50)
    length = np.random.randint(50, 150)
    angle = np.random.uniform(0, 2 * np.pi)
    
    end_x = int(start_x + length * np.cos(angle))
    end_y = int(start_y + length * np.sin(angle))
    
    # Draw scratch
    cv2.line(image, (start_x, start_y), (end_x, end_y), (100, 100, 120), 2)
    
    # Add annotation
    cx = (start_x + end_x) // 2
    cy = (start_y + end_y) // 2
    w = abs(end_x - start_x) + 10
    h = abs(end_y - start_y) + 10
    
    annotations.append({
        "type": "scratch",
        "center": {"x": cx, "y": cy},
        "bounding_box": {
            "x": min(start_x, end_x) - 5,
            "y": min(start_y, end_y) - 5,
            "width": w,
            "height": h
        },
        "severity": "medium"
    })
    
    return image


def add_discoloration(image, annotations):
    """Add a discoloration defect"""
    height, width = image.shape[:2]
    
    # Random position and size
    cx = np.random.randint(80, width - 80)
    cy = np.random.randint(80, height - 80)
    radius = np.random.randint(20, 50)
    
    # Create discolored area
    overlay = image.copy()
    color = (np.random.randint(80, 150), np.random.randint(40, 100), np.random.randint(40, 80))
    cv2.circle(overlay, (cx, cy), radius, color, -1)
    
    # Blend
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    
    annotations.append({
        "type": "discoloration",
        "center": {"x": cx, "y": cy},
        "bounding_box": {
            "x": cx - radius,
            "y": cy - radius,
            "width": radius * 2,
            "height": radius * 2
        },
        "severity": "low"
    })
    
    return image


def add_missing_component(image, annotations):
    """Add a missing component defect (dark empty area)"""
    height, width = image.shape[:2]
    
    # Random position and size
    x = np.random.randint(100, width - 100)
    y = np.random.randint(100, height - 100)
    w = np.random.randint(30, 60)
    h = np.random.randint(20, 40)
    
    # Create empty pad area (darker)
    cv2.rectangle(image, (x, y), (x+w, y+h), (20, 40, 20), -1)
    
    annotations.append({
        "type": "missing_component",
        "center": {"x": x + w//2, "y": y + h//2},
        "bounding_box": {
            "x": x,
            "y": y,
            "width": w,
            "height": h
        },
        "severity": "high"
    })
    
    return image


def add_contamination(image, annotations):
    """Add contamination defects (small particles)"""
    height, width = image.shape[:2]
    
    # Add multiple small particles
    for _ in range(np.random.randint(2, 5)):
        x = np.random.randint(50, width - 50)
        y = np.random.randint(50, height - 50)
        radius = np.random.randint(3, 8)
        
        # Random dark particle
        color = (np.random.randint(20, 60),) * 3
        cv2.circle(image, (x, y), radius, color, -1)
        
        annotations.append({
            "type": "contamination",
            "center": {"x": x, "y": y},
            "bounding_box": {
                "x": x - radius,
                "y": y - radius,
                "width": radius * 2,
                "height": radius * 2
            },
            "severity": "low"
        })
    
    return image


def add_crack(image, annotations):
    """Add a crack defect"""
    height, width = image.shape[:2]
    
    # Random crack path
    start_x = np.random.randint(100, width - 100)
    start_y = np.random.randint(100, height - 100)
    
    points = [(start_x, start_y)]
    for _ in range(np.random.randint(3, 6)):
        dx = np.random.randint(-30, 30)
        dy = np.random.randint(-30, 30)
        new_x = np.clip(points[-1][0] + dx, 0, width - 1)
        new_y = np.clip(points[-1][1] + dy, 0, height - 1)
        points.append((int(new_x), int(new_y)))
    
    # Draw crack
    for i in range(len(points) - 1):
        cv2.line(image, points[i], points[i+1], (10, 10, 10), 1)
    
    # Calculate bounding box
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    
    annotations.append({
        "type": "crack",
        "center": {"x": sum(xs) // len(xs), "y": sum(ys) // len(ys)},
        "bounding_box": {
            "x": min(xs) - 5,
            "y": min(ys) - 5,
            "width": max(xs) - min(xs) + 10,
            "height": max(ys) - min(ys) + 10
        },
        "severity": "critical"
    })
    
    return image


def generate_samples(output_dir: str, num_defective: int = 5, num_clean: int = 3):
    """Generate sample images with annotations"""
    
    output_dir = Path(output_dir)
    defective_dir = output_dir / "defective"
    clean_dir = output_dir / "non_defective"
    
    defective_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    
    all_annotations = {}
    
    # Generate defective images
    print("Generating defective samples...")
    defect_functions = [
        add_scratch, add_discoloration, add_missing_component, 
        add_contamination, add_crack
    ]
    
    for i in range(num_defective):
        image = create_pcb_background()
        annotations = []
        
        # Add 1-3 random defects
        num_defects = np.random.randint(1, 4)
        selected_defects = np.random.choice(defect_functions, num_defects, replace=True)
        
        for defect_fn in selected_defects:
            image = defect_fn(image, annotations)
        
        # Save image
        filename = f"defective_{i+1:03d}.jpg"
        filepath = defective_dir / filename
        cv2.imwrite(str(filepath), image)
        
        all_annotations[filename] = {
            "is_defective": True,
            "defects": annotations
        }
        print(f"  Created: {filename} with {len(annotations)} defects")
    
    # Generate clean images
    print("Generating non-defective samples...")
    for i in range(num_clean):
        image = create_pcb_background()
        
        # Save image
        filename = f"clean_{i+1:03d}.jpg"
        filepath = clean_dir / filename
        cv2.imwrite(str(filepath), image)
        
        all_annotations[filename] = {
            "is_defective": False,
            "defects": []
        }
        print(f"  Created: {filename}")
    
    # Save annotations
    annotations_file = output_dir / "annotations.json"
    with open(annotations_file, 'w') as f:
        json.dump(all_annotations, f, indent=2)
    
    print(f"\nAnnotations saved to: {annotations_file}")
    print(f"Total: {num_defective} defective, {num_clean} clean samples")


if __name__ == "__main__":
    output_dir = "sample_images"
    generate_samples(output_dir, num_defective=5, num_clean=3)
