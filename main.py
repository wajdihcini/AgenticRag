import os
import argparse
from PIL import Image
from ocr_engine import OCREngine, get_ordered_text
from vlm_engine import VLMEngine
from rag_engine import RAGEngine
from agent import create_document_agent, region_images as global_region_images
import agent as agent_module

def main():
    parser = argparse.ArgumentParser(description="Local Multimodal Document Intelligence Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--query", type=str, default="What is in this document?", help="Query to ask the agent")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: File {args.image} not found.")
        return

    print("--- Phase 1: OCR & Layout Analysis ---")
    ocr = OCREngine()
    ocr_regions = ocr.get_ocr_regions(args.image)
    layout_regions = ocr.get_layout_regions(args.image)
    
    # Simple reading order (top to bottom) if LayoutReader is not fully integrated
    reading_order = list(range(len(ocr_regions)))
    ordered_text = get_ordered_text(ocr_regions, reading_order)
    
    print(f"Extracted {len(ocr_regions)} text regions and {len(layout_regions)} layout regions.")

    print("--- Phase 2: Region Processing ---")
    pil_img = Image.open(args.image)
    for r in layout_regions:
        cropped = ocr.crop_region(pil_img, r.bbox)
        agent_module.region_images[r.region_id] = {
            'image': cropped,
            'type': r.region_type,
            'bbox': r.bbox
        }

    print("--- Phase 3: RAG Initialization (Optional) ---")
    rag = RAGEngine()
    chunks = []
    for i, item in enumerate(ordered_text):
        chunks.append({
            "id": f"chunk_{i}",
            "text": item["text"],
            "metadata": {"position": item["position"], "page": 0}
        })
    rag.add_chunks(chunks)

    print("--- Phase 4: Agent Execution ---")
    ordered_text_str = "\n".join([f"[{it['position']}] {it['text']}" for it in ordered_text[:50]])
    layout_regions_str = "\n".join([f"- Region {r.region_id}: {r.region_type} (conf: {r.confidence:.2f})" for r in layout_regions])
    
    system_prompt = f"""You are a Document Intelligence Agent.
## Document Text (OCR order)
{ordered_text_str}

## Layout Regions
{layout_regions_str}

Use AnalyzeChart and AnalyzeTable for visual regions.
"""
    
    agent_executor = create_document_agent(system_prompt)
    response = agent_executor.run(args.query)
    
    print("\n" + "="*60)
    print("Agent Final Response:")
    print(response)
    print("="*60)

if __name__ == "__main__":
    main()
