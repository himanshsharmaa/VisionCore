"""
Create synthetic test video for VisionCore live demonstration.
Generates video with moving boxes simulating pedestrians, bicycles, motorcycles.
"""
import cv2
import numpy as np
from pathlib import Path

def create_test_video(output_path: str, duration_sec: int = 10, fps: int = 30):
    """Create a synthetic test video with moving VRU-like objects."""
    
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = duration_sec * fps
    
    # Define moving objects (simulating VRUs)
    # Each: {x_start, y_start, x_speed, y_speed, width, height, color, label}
    objects = [
        # Pedestrian crossing left to right (crosswalk area)
        {"x": 50, "y": 200, "vx": 3, "vy": 0, "w": 40, "h": 80, "color": (0, 255, 0), "label": "person"},
        # Another pedestrian
        {"x": 100, "y": 250, "vx": 2, "vy": 0.5, "w": 35, "h": 75, "color": (0, 255, 0), "label": "person"},
        # Cyclist moving faster
        {"x": 300, "y": 150, "vx": 5, "vy": -0.2, "w": 50, "h": 100, "color": (255, 0, 0), "label": "bicycle"},
        # Motorcycle
        {"x": 400, "y": 300, "vx": 7, "vy": 0, "w": 60, "h": 120, "color": (0, 0, 255), "label": "motorcycle"},
        # Another pedestrian from right to left
        {"x": 580, "y": 220, "vx": -2.5, "vy": 0, "w": 38, "h": 78, "color": (0, 255, 0), "label": "person"},
    ]
    
    print(f"Creating {duration_sec}s test video at {fps} FPS...")
    
    for frame_idx in range(total_frames):
        # Create frame with gradient background (simulates road)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Road gradient
        for y in range(height):
            intensity = int(50 + (y / height) * 100)
            frame[y, :] = [intensity, intensity, intensity]
        
        # Add lane markings
        cv2.line(frame, (0, height//2), (width, height//2), (100, 100, 100), 2)
        cv2.line(frame, (0, height//3), (width, height//3), (100, 100, 100), 1)
        cv2.line(frame, (0, 2*height//3), (width, 2*height//3), (100, 100, 100), 1)
        
        # Crosswalk zone (danger zone)
        crosswalk_x1, crosswalk_y1 = 200, 150
        crosswalk_x2, crosswalk_y2 = 450, 350
        cv2.rectangle(frame, (crosswalk_x1, crosswalk_y1), (crosswalk_x2, crosswalk_y2), (0, 255, 255), 2)
        cv2.putText(frame, "DANGER ZONE", (crosswalk_x1 + 10, crosswalk_y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Update and draw each object
        for obj in objects:
            # Update position
            obj["x"] += obj["vx"]
            obj["y"] += obj["vy"]
            
            # Wrap around or bounce
            if obj["x"] > width + obj["w"]:
                obj["x"] = -obj["w"]
            elif obj["x"] < -obj["w"]:
                obj["x"] = width + obj["w"]
            if obj["y"] > height + obj["h"]:
                obj["y"] = -obj["h"]
            elif obj["y"] < -obj["h"]:
                obj["y"] = height + obj["h"]
            
            # Draw bounding box
            x, y, w, h = int(obj["x"]), int(obj["y"]), obj["w"], obj["h"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), obj["color"], 2)
            
            # Label
            cv2.putText(frame, obj["label"], (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, obj["color"], 1)
            
            # Center point
            cv2.circle(frame, (x + w//2, y + h//2), 3, obj["color"], -1)
        
        # Frame counter
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Time: {frame_idx/fps:.1f}s", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
        
        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}/{total_frames}")
    
    out.release()
    print(f"Test video saved to: {output_path}")

if __name__ == "__main__":
    output = Path("data/videos/synthetic_test.mp4")
    create_test_video(str(output), duration_sec=15, fps=30)