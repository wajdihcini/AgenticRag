import os
import sys

# Disable PIR and oneDNN for stability in Paddle 2.x
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_use_onednn"] = "0"

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from paddleocr import PaddleOCR, PPStructure
from PIL import Image

@dataclass
class OCRRegion:
    text: str
    bbox: list  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float
    
    @property
    def bbox_xyxy(self):
        """Return bbox as [x1, y1, x2, y2] format."""
        x_coords = [p[0] for p in self.bbox]
        y_coords = [p[1] for p in self.bbox]
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

@dataclass
class LayoutRegion:
    region_id: int
    region_type: str
    bbox: list  # [x1, y1, x2, y2]
    confidence: float

class OCREngine:
    def __init__(self, use_gpu: bool = False):
        # Stable PaddleOCR 2.x initialization
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=use_gpu)
        # PPStructure replaces LayoutDetection in 2.x
        self.layout_engine = PPStructure(show_log=False, use_gpu=use_gpu)

    def get_ocr_regions(self, image_path: str) -> List[OCRRegion]:
        result = self.ocr.ocr(image_path, cls=True)
        ocr_regions = []
        if result and result[0]:
            for line in result[0]:
                box = line[0]
                text, score = line[1]
                ocr_regions.append(OCRRegion(
                    text=text,
                    bbox=np.array(box).astype(int).tolist(),
                    confidence=score
                ))
        return ocr_regions

    def get_layout_regions(self, image_path: str) -> List[LayoutRegion]:
        # PPStructure returns results differently
        img = cv2.imread(image_path)
        layout_result = self.layout_engine(img)
        layout_regions = []
        for i, region in enumerate(layout_result):
            # region is a dict with 'bbox' and 'type'
            layout_regions.append(LayoutRegion(
                region_id=i,
                region_type=region['type'],
                bbox=region['bbox'],
                confidence=1.0 # PPStructure regions don't always have a score here
            ))
        return layout_regions

    @staticmethod
    def crop_region(image: Image.Image, bbox: list, padding: int = 10) -> Image.Image:
        x1, y1, x2, y2 = bbox
        width, height = image.size
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)
        return image.crop((x1, y1, x2, y2))

def visualize_reading_order(ocr_regions: List[OCRRegion], image_array: np.ndarray, reading_order: List[int], title: str = "Reading Order"):
    fig, ax = plt.subplots(1, figsize=(10, 14))
    ax.imshow(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB))
    
    order_map = {i: order for i, order in enumerate(reading_order)}
    
    for i, region in enumerate(ocr_regions):
        bbox = region.bbox
        if bbox and len(bbox) >= 4:
            ax.add_patch(patches.Polygon(bbox, linewidth=2, edgecolor='blue', facecolor='none', alpha=0.7))
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            ax.text(sum(xs)/len(xs), sum(ys)/len(ys), 
                    str(order_map.get(i, i)),
                    fontsize=13, color='red', 
                    ha='center', va='center', fontweight='bold')
    
    ax.set_title(title, fontsize=14)
    ax.axis('off')
    plt.tight_layout()
    plt.show()

def get_ordered_text(ocr_regions: List[OCRRegion], reading_order: List[int]) -> List[Dict[str, Any]]:
    indexed_regions = [(reading_order[i], i, ocr_regions[i]) for i in range(len(ocr_regions))]
    indexed_regions.sort(key=lambda x: x[0])  
    
    ordered_text = []
    for position, original_idx, region in indexed_regions:
        ordered_text.append({
            "position": position,
            "text": region.text,
            "confidence": region.confidence,
            "bbox": region.bbox_xyxy
        })
    return ordered_text
