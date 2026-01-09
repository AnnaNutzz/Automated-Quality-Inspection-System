"""
Generate sample defective and non-defective images for testing.
Uses a real PCB image as base and adds realistic defects on top.
"""

import cv2
import numpy as np
import os
import json
from pathlib import Path


def load_base_pcb(base_image_path: str, width=640, height=480):
    """Load the base PCB image and resize it"""
    if os.path.exists(base_image_path):
        image = cv2.imread(base_image_path)
        if image is not None:
            return cv2.resize(image, (width, height))
    
    # Fallback: create a simple PCB pattern if no base image
    return create_simple_pcb(width, height)


def create_simple_pcb(width=640, height=480):
    """Create a simple PCB pattern as fallback"""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = [40, 120, 40]  # Green PCB base (BGR)
    
    # Add texture
    noise = np.random.randint(-5, 5, (height, width, 3), dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add golden circuit traces
    for _ in range(50):
        pt1 = (np.random.randint(0, width), np.random.randint(0, height))
        # Create more structured traces (horizontal/vertical bias)
        if np.random.random() > 0.3:
            # Horizontal or vertical
            if np.random.random() > 0.5:
                pt2 = (np.random.randint(0, width), pt1[1])
            else:
                pt2 = (pt1[0], np.random.randint(0, height))
        else:
            pt2 = (np.random.randint(0, width), np.random.randint(0, height))
        cv2.line(image, pt1, pt2, (40, 180, 180), 1)  # Golden traces
    
    # Add via holes
    for _ in range(30):
        x = np.random.randint(20, width - 20)
        y = np.random.randint(20, height - 20)
        cv2.circle(image, (x, y), 3, (60, 60, 60), -1)
        cv2.circle(image, (x, y), 2, (140, 140, 140), -1)
    
    return image


def add_stain(image, annotations):
    """Add a circular stain defect (like water/chemical stain)"""
    height, width = image.shape[:2]
    
    cx = np.random.randint(80, width - 80)
    cy = np.random.randint(80, height - 80)
    radius = np.random.randint(15, 40)
    
    # Create semi-transparent stain
    overlay = image.copy()
    # Brownish/yellowish stain color
    color = (
        np.random.randint(30, 80),
        np.random.randint(80, 140),
        np.random.randint(100, 180)
    )
    cv2.circle(overlay, (cx, cy), radius, color, -1)
    
    # Add irregular edge
    for _ in range(5):
        offset_x = np.random.randint(-10, 10)
        offset_y = np.random.randint(-10, 10)
        small_radius = np.random.randint(5, 15)
        cv2.circle(overlay, (cx + offset_x, cy + offset_y), small_radius, color, -1)
    
    # Blend with original - high opacity for visibility
    alpha = 0.8
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    
    annotations.append({
        "type": "stain",
        "center": {"x": int(cx), "y": int(cy)},
        "bounding_box": {
            "x": int(cx - radius - 10),
            "y": int(cy - radius - 10),
            "width": int((radius + 10) * 2),
            "height": int((radius + 10) * 2)
        },
        "severity": "low"
    })
    
    return image


def add_hair(image, annotations):
    """Add a hair/fiber contamination"""
    height, width = image.shape[:2]
    
    # Random starting point
    start_x = np.random.randint(50, width - 50)
    start_y = np.random.randint(50, height - 50)
    
    # Create curved hair path
    points = [(start_x, start_y)]
    for _ in range(np.random.randint(4, 8)):
        dx = np.random.randint(10, 40) * (1 if np.random.random() > 0.5 else -1)
        dy = np.random.randint(5, 20) * (1 if np.random.random() > 0.5 else -1)
        new_x = np.clip(points[-1][0] + dx, 10, width - 10)
        new_y = np.clip(points[-1][1] + dy, 10, height - 10)
        points.append((int(new_x), int(new_y)))
    
    # Draw hair as visible dark line
    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [pts], False, (15, 15, 20), 2, cv2.LINE_AA)
    
    # Calculate bounding box
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    
    annotations.append({
        "type": "hair",
        "center": {"x": int(sum(xs) // len(xs)), "y": int(sum(ys) // len(ys))},
        "bounding_box": {
            "x": int(min(xs) - 5),
            "y": int(min(ys) - 5),
            "width": int(max(xs) - min(xs) + 10),
            "height": int(max(ys) - min(ys) + 10)
        },
        "severity": "low"
    })
    
    return image


def add_dust_particles(image, annotations):
    """Add dust/particle contamination"""
    height, width = image.shape[:2]
    
    # Add cluster of particles
    center_x = np.random.randint(80, width - 80)
    center_y = np.random.randint(80, height - 80)
    
    particle_points = []
    for _ in range(np.random.randint(3, 8)):
        x = center_x + np.random.randint(-30, 30)
        y = center_y + np.random.randint(-30, 30)
        radius = np.random.randint(2, 5)
        
        # Dark particles
        color = tuple([np.random.randint(10, 50)] * 3)
        cv2.circle(image, (x, y), radius, color, -1)
        particle_points.append((x, y, radius))
    
    # Calculate overall bounding box
    all_x = [p[0] for p in particle_points]
    all_y = [p[1] for p in particle_points]
    
    annotations.append({
        "type": "dust",
        "center": {"x": int(center_x), "y": int(center_y)},
        "bounding_box": {
            "x": int(min(all_x) - 5),
            "y": int(min(all_y) - 5),
            "width": int(max(all_x) - min(all_x) + 10),
            "height": int(max(all_y) - min(all_y) + 10)
        },
        "severity": "low"
    })
    
    return image


def add_scratch(image, annotations):
    """Add a scratch mark on the PCB surface"""
    height, width = image.shape[:2]
    
    start_x = np.random.randint(50, width - 50)
    start_y = np.random.randint(50, height - 50)
    length = np.random.randint(60, 150)
    angle = np.random.uniform(0, 2 * np.pi)
    
    end_x = int(start_x + length * np.cos(angle))
    end_y = int(start_y + length * np.sin(angle))
    
    # Clip to image bounds
    end_x = np.clip(end_x, 10, width - 10)
    end_y = np.clip(end_y, 10, height - 10)
    
    # Light colored scratch (exposed copper/substrate)
    cv2.line(image, (start_x, start_y), (end_x, end_y), (180, 200, 210), 2)
    
    cx = (start_x + end_x) // 2
    cy = (start_y + end_y) // 2
    
    annotations.append({
        "type": "scratch",
        "center": {"x": int(cx), "y": int(cy)},
        "bounding_box": {
            "x": int(min(start_x, end_x) - 5),
            "y": int(min(start_y, end_y) - 5),
            "width": int(abs(end_x - start_x) + 10),
            "height": int(abs(end_y - start_y) + 10)
        },
        "severity": "medium"
    })
    
    return image


def add_solder_blob(image, annotations):
    """Add excess solder blob defect"""
    height, width = image.shape[:2]
    
    cx = np.random.randint(60, width - 60)
    cy = np.random.randint(60, height - 60)
    
    # Irregular blob shape
    radius = np.random.randint(8, 20)
    
    # Silvery solder color
    color = (180, 180, 190)
    cv2.circle(image, (cx, cy), radius, color, -1)
    
    # Add highlight for 3D effect
    highlight_offset = radius // 3
    cv2.circle(image, (cx - highlight_offset, cy - highlight_offset), 
               radius // 3, (210, 210, 220), -1)
    
    annotations.append({
        "type": "solder_blob",
        "center": {"x": int(cx), "y": int(cy)},
        "bounding_box": {
            "x": int(cx - radius - 2),
            "y": int(cy - radius - 2),
            "width": int((radius + 2) * 2),
            "height": int((radius + 2) * 2)
        },
        "severity": "medium"
    })
    
    return image


def generate_samples(output_dir: str, num_defective: int = 5, num_clean: int = 3):
    """Generate sample images with annotations"""
    
    output_dir = Path(output_dir)
    defective_dir = output_dir / "defective"
    clean_dir = output_dir / "non_defective"
    
    defective_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    
    # Path to base PCB image
    base_pcb_path = output_dir / "non_defective" / "image.png"
    
    all_annotations = {}
    
    # Available defect functions
    defect_functions = [
        add_stain, add_hair, add_dust_particles, 
        add_scratch, add_solder_blob
    ]
    
    # Generate defective images
    print("Generating defective samples...")
    for i in range(num_defective):
        # Load fresh copy of base PCB
        image = load_base_pcb(str(base_pcb_path))
        annotations = []
        
        # Add 1-2 random defects (fewer to be more realistic)
        num_defects = np.random.randint(1, 3)
        selected_defects = np.random.choice(defect_functions, num_defects, replace=False)
        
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
        defect_types = [d["type"] for d in annotations]
        print(f"  Created: {filename} with defects: {defect_types}")
    
    # Generate clean images (slight variations of base)
    print("Generating non-defective samples...")
    for i in range(num_clean):
        # Load base PCB
        image = load_base_pcb(str(base_pcb_path))
        
        # Add very slight noise variation to make each unique
        noise = np.random.randint(-3, 3, image.shape, dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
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
