import ollama
import asyncio
from typing import List, Dict, Any, Callable
from vlm_engine import VLMEngine
from PIL import Image
import os
import json
import re

# Global engine instances
vlm_engine = None
region_images = {}

def AnalyzeChart(region_id: int) -> str:
    """Analyze a chart or figure region using local VLM."""
    if region_id not in region_images:
        return f"Error: Region {region_id} not found."
    
    img = region_images[region_id]['image']
    return vlm_engine.analyze_chart(img)

def AnalyzeTable(region_id: int) -> str:
    """Extract structured data from a table region using local VLM."""
    if region_id not in region_images:
        return f"Error: Region {region_id} not found."
    
    img = region_images[region_id]['image']
    return vlm_engine.analyze_table(img)

class DocumentAgent:
    def __init__(self, system_prompt: str, model_name: str = "qwen3-vl:4b", host: str = "http://localhost:11434"):
        global vlm_engine
        vlm_engine = VLMEngine(model_name=model_name, host=host)
        self.model = model_name
        self.system_prompt = system_prompt
        self.client = ollama.Client(host=host)
        self.tools = {
            "AnalyzeChart": AnalyzeChart,
            "AnalyzeTable": AnalyzeTable
        }
        self.tool_definitions = [
            {
                'type': 'function',
                'function': {
                    'name': 'AnalyzeChart',
                    'description': 'Analyze a chart or figure region using local VLM.',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'region_id': {'type': 'integer', 'description': 'The ID of the layout region to analyze.'},
                        },
                        'required': ['region_id'],
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'AnalyzeTable',
                    'description': 'Extract structured data from a table region using local VLM.',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'region_id': {'type': 'integer', 'description': 'The ID of the layout region to analyze.'},
                        },
                        'required': ['region_id'],
                    },
                },
            }
        ]

    def run(self, user_input: str) -> str:
        messages = [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': user_input}
        ]
        
        print(f"Agent thinking about: {user_input}")
        
        for turn in range(5):
            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=self.tool_definitions,
            )
            
            message = response['message']
            content = message.get('content', '')
            messages.append(message)
            
            # 1. Check for formal tool_calls
            tool_calls = message.get('tool_calls', [])
            
            # 2. Check for manual tool calls if tool_calls is empty
            if not tool_calls and content:
                # Regex to find AnalyzeChart(0) or AnalyzeTable(0)
                # Pattern handles AnalyzeChart(0) or AnalyzeChart(id=0) or AnalyzeChart(region_id=0)
                matches = re.findall(r'(AnalyzeChart|AnalyzeTable)\((?:region_id=)?(\d+)\)', content)
                for func, rid in matches:
                    tool_calls.append({
                        'function': {
                            'name': func,
                            'arguments': {'region_id': int(rid)}
                        }
                    })
            
            if not tool_calls:
                return content if content else "No response from model."
            
            for tool_call in tool_calls:
                function_name = tool_call['function']['name']
                args = tool_call['function']['arguments']
                
                print(f"Calling tool: {function_name} with args: {args}")
                
                if function_name in self.tools:
                    try:
                        result = self.tools[function_name](**args)
                        messages.append({
                            'role': 'tool',
                            'content': str(result),
                        })
                    except Exception as e:
                        messages.append({
                            'role': 'tool',
                            'content': f"Error executing tool: {str(e)}",
                        })
                else:
                    messages.append({
                        'role': 'tool',
                        'content': f"Error: Tool {function_name} not found.",
                    })
        
        return "Error: Maximum number of tool iterations reached."

def create_document_agent(system_prompt: str, model_name: str = "qwen3-vl:4b", host: str = "http://localhost:11434"):
    return DocumentAgent(system_prompt, model_name, host)
