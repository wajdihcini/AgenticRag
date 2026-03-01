from ollama import Client
import base64
from io import BytesIO
from PIL import Image
from typing import List, Dict, Any

CHART_ANALYSIS_PROMPT = """Analyze this chart/figure image and extract:
1. Chart Type: (line, bar, scatter, pie, etc.)
2. Title: (if visible)
3. Axes: X-axis label, Y-axis label, and tick values
4. Data Points: Key values
5. Trends: Overall pattern description
6. Legend: (if present)

Return a structured response.
"""

TABLE_ANALYSIS_PROMPT = """Extract structured data from this table image:
1. Identify Structure: Column headers, row labels, data cells
2. Extract All Data: Preserve exact values
3. Handle Special Cases: Merged cells, empty cells

Return a structured response.
"""

class VLMEngine:
    def __init__(self, model_name: str = "qwen3-vl:4b", host: str = "http://localhost:11434"):
        self.model_name = model_name
        self.client = Client(host=host)

    def image_to_base64(self, img: Image.Image) -> str:
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def analyze_image(self, img: Image.Image, prompt: str) -> str:
        # For Ollama library, we usually pass the path or bytes. 
        # Since we have PIL Image, we convert to bytes.
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_bytes = buffer.getvalue()

        response = self.client.chat(
            model=self.model_name,
            messages=[{
                'role': 'user',
                'content': prompt,
                'images': [img_bytes]
            }],
        )
        return response.message.content

    def analyze_chart(self, img: Image.Image) -> str:
        return self.analyze_image(img, CHART_ANALYSIS_PROMPT)

    def analyze_table(self, img: Image.Image) -> str:
        return self.analyze_image(img, TABLE_ANALYSIS_PROMPT)
