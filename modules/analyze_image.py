"""
Image Analysis Module for VLLM
Analyzes images for structure complexity, texture complexity, and transparency
"""

import base64
import json
import requests
from pathlib import Path
from typing import Dict, Any, Optional, Literal
from PIL import Image
from io import BytesIO


class ImageAnalyzer:
    """Analyzes images using VLLM server for 3D generation parameters"""
    
    def __init__(
        self,
        vllm_endpoint: str = "http://localhost:8001/v1/chat/completions",
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        temperature: float = 0.1,
        max_tokens: int = 500
    ):
        """
        Initialize the Image Analyzer
        
        Args:
            vllm_endpoint: VLLM API endpoint
            model_name: Model name to use
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens: Maximum tokens in response
        """
        self.vllm_endpoint = vllm_endpoint
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64 string"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def encode_pil_to_base64(self, image: Image.Image) -> str:
        """Encode PIL Image to base64 string"""
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    def analyze_image(
        self,
        image_path: Optional[str] = None,
        image: Optional[Image.Image] = None,
        return_json: bool = True
    ) -> Dict[str, Any]:
        """
        Analyze an image for 3D generation parameters
        
        Args:
            image_path: Path to image file
            image: PIL Image object (alternative to image_path)
            return_json: Whether to parse response as JSON
            
        Returns:
            Dictionary with analysis results:
            {
                "structure_complexity": "low" | "medium" | "high",
                "texture_complexity": "low" | "medium" | "high",
                "is_transparent": bool,
                "transparency_type": "none" | "glass" | "plastic" | "liquid" | "other",
                "confidence": float,
                "reasoning": str
            }
        """
        # Encode image
        if image_path:
            base64_image = self.encode_image_to_base64(image_path)
        elif image:
            base64_image = self.encode_pil_to_base64(image)
        else:
            raise ValueError("Either image_path or image must be provided")
        
        # Craft the analysis prompt
        system_prompt = """You are an expert 3D artist and computer graphics analyst. 
Your task is to analyze images and determine their 3D generation complexity and material properties."""
        
        user_prompt = """Analyze this image and provide the following information:

1. **Structure Complexity**: How geometrically complex is the object?
   - LOW: Simple shapes (sphere, cube, cylinder, basic forms)
   - MEDIUM: Moderate detail (furniture, simple characters, basic architecture)
   - HIGH: Complex geometry (intricate patterns, detailed characters, complex architecture)

2. **Texture Complexity**: How detailed is the surface?
   - LOW: Solid colors, simple patterns, minimal detail
   - MEDIUM: Some surface detail, basic materials, moderate patterns
   - HIGH: Rich textures, fine details, complex materials, intricate patterns

3. **Transparency**: Does the object have transparent/translucent materials?
   - Check if it's made of glass, crystal, plastic, liquid, or other see-through materials
   - Consider: windows, bottles, cups, glasses, transparent containers, water, ice, etc.

Please respond in the following JSON format:
{
    "structure_complexity": "low|medium|high",
    "texture_complexity": "low|medium|high",
    "is_transparent": true|false,
    "transparency_type": "none|glass|plastic|liquid|crystal|other",
    "confidence": 0.0-1.0,
    "reasoning": "Brief explanation of your analysis"
}

Respond ONLY with valid JSON, no other text."""

        # Prepare the request
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        },
                        {
                            "type": "text",
                            "text": user_prompt
                        }
                    ]
                }
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False
        }
        
        # Send request to VLLM
        try:
            response = requests.post(
                self.vllm_endpoint,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            
            if return_json:
                # Try to parse JSON from response
                try:
                    # Remove markdown code blocks if present
                    if "```json" in content:
                        content = content.split("```json")[1].split("```")[0].strip()
                    elif "```" in content:
                        content = content.split("```")[1].split("```")[0].strip()
                    
                    analysis = json.loads(content)
                    return analysis
                except json.JSONDecodeError as e:
                    # Fallback: return raw content
                    return {
                        "error": "Failed to parse JSON",
                        "raw_response": content,
                        "parse_error": str(e)
                    }
            else:
                return {"raw_response": content}
                
        except requests.exceptions.RequestException as e:
            return {
                "error": "Request failed",
                "details": str(e)
            }
    
    def get_generation_params(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert analysis results to suggested 3D generation parameters
        
        Args:
            analysis: Output from analyze_image()
            
        Returns:
            Dictionary with suggested generation parameters
        """
        if "error" in analysis:
            # Return default/safe parameters
            return {
                "octree_resolution": 256,
                "scale": 0.3,
                "steps": 25,
                "num_latents": 32768,
                "chunk_size": 8000,
                "remove_bg": True
            }
        
        # Map complexity to parameters
        structure = analysis.get("structure_complexity", "medium").lower()
        texture = analysis.get("texture_complexity", "medium").lower()
        is_transparent = analysis.get("is_transparent", False)
        
        # Octree resolution based on structure complexity
        octree_map = {
            "low": 256,
            "medium": 512,
            "high": 1024
        }
        octree_resolution = octree_map.get(structure, 512)
        
        # Scale based on structure complexity
        scale_map = {
            "low": 0.5,
            "medium": 0.3,
            "high": 0.2
        }
        scale = scale_map.get(structure, 0.3)
        
        # Steps based on texture complexity
        steps_map = {
            "low": 25,
            "medium": 50,
            "high": 75
        }
        steps = steps_map.get(texture, 50)
        
        # Num latents based on overall complexity
        complexity_score = 0
        if structure == "high": complexity_score += 2
        elif structure == "medium": complexity_score += 1
        if texture == "high": complexity_score += 2
        elif texture == "medium": complexity_score += 1
        
        num_latents_map = {
            0: 16384,  # Both low
            1: 24576,  # One medium
            2: 32768,  # Both medium or one high
            3: 49152,  # One high, one medium
            4: 65536   # Both high
        }
        num_latents = num_latents_map.get(min(complexity_score, 4), 32768)
        
        # Chunk size based on resolution
        chunk_size = 8000 if octree_resolution <= 512 else 4000
        
        return {
            "octree_resolution": octree_resolution,
            "scale": scale,
            "steps": steps,
            "num_latents": num_latents,
            "chunk_size": chunk_size,
            "remove_bg": True,
            "is_transparent": is_transparent,
            "transparency_type": analysis.get("transparency_type", "none"),
            "analysis": analysis
        }


def analyze_image_quick(
    image_path: str,
    vllm_endpoint: str = "http://localhost:8000/v1/chat/completions",
    model_name: str = "Qwen/Qwen2-VL-7B-Instruct"
) -> Dict[str, Any]:
    """
    Quick helper function to analyze an image
    
    Args:
        image_path: Path to image
        vllm_endpoint: VLLM server endpoint
        model_name: Model to use
        
    Returns:
        Analysis results with suggested parameters
    """
    analyzer = ImageAnalyzer(vllm_endpoint=vllm_endpoint, model_name=model_name)
    analysis = analyzer.analyze_image(image_path=image_path)
    params = analyzer.get_generation_params(analysis)
    return params


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python analyze_image.py <image_path> [vllm_endpoint]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    vllm_endpoint = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000/v1/chat/completions"
    
    print(f"Analyzing image: {image_path}")
    print(f"VLLM endpoint: {vllm_endpoint}")
    print()
    
    analyzer = ImageAnalyzer(vllm_endpoint=vllm_endpoint)
    
    print("Analyzing...")
    analysis = analyzer.analyze_image(image_path=image_path)
    
    print("\n" + "="*60)
    print("ANALYSIS RESULTS")
    print("="*60)
    print(json.dumps(analysis, indent=2))
    
    print("\n" + "="*60)
    print("SUGGESTED GENERATION PARAMETERS")
    print("="*60)
    params = analyzer.get_generation_params(analysis)
    print(json.dumps(params, indent=2))

