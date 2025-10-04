"""
Configuration file for the AI Chatbot Application

This file contains default settings and configurations that can be easily modified
without changing the main application code.
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class AppConfig:
    """Application-wide configuration settings"""
    
    # Server settings
    SERVER_HOST: str = "127.0.0.1"  # localhost
    SERVER_PORT: int = 7860
    SHARE_PUBLIC: bool = False
    DEBUG_MODE: bool = True
    
    # Model settings
    DEFAULT_MODEL: str = "BlenderBot-400M"
    AUTO_LOAD_MODEL: bool = False
    
    # Memory settings
    MAX_CONVERSATION_ENTRIES: int = 10
    MAX_CONTEXT_MESSAGES: int = 20
    
    # UI settings
    CHAT_HEIGHT: int = 500
    MAX_INPUT_LINES: int = 2
    THEME: str = "soft"  # Options: "default", "soft", "monochrome"
    
    # Performance settings
    STREAMING_DELAY: float = 0.05  # Delay between words in streaming mode
    MAX_INPUT_LENGTH: int = 512
    MAX_RESPONSE_LENGTH: int = 200
    
    # Default model parameters
    DEFAULT_TEMPERATURE: float = 0.7
    DEFAULT_MAX_LENGTH: int = 100
    DEFAULT_TOP_P: float = 0.9
    DEFAULT_TOP_K: int = 50
    DEFAULT_REPETITION_PENALTY: float = 1.1


# Available models configuration
AVAILABLE_MODELS = {
    "BlenderBot-400M": {
        "model_id": "facebook/blenderbot-400M-distill",
        "type": "blenderbot",
        "description": "Facebook's conversational AI model - best for general chat",
        "recommended": True,
        "memory_usage": "Medium",
        "speed": "Medium"
    },
    "DialoGPT-Medium": {
        "model_id": "microsoft/DialoGPT-medium", 
        "type": "gpt",
        "description": "Microsoft's conversational GPT model - good for creative responses",
        "recommended": True,
        "memory_usage": "High",
        "speed": "Slow"
    },
    "DialoGPT-Small": {
        "model_id": "microsoft/DialoGPT-small",
        "type": "gpt", 
        "description": "Lighter version of DialoGPT - faster, less resource-intensive",
        "recommended": False,
        "memory_usage": "Low",
        "speed": "Fast"
    }
}

# Parameter ranges for UI sliders
PARAMETER_RANGES = {
    "temperature": {
        "min": 0.1,
        "max": 2.0,
        "step": 0.1,
        "default": 0.7
    },
    "max_length": {
        "min": 20,
        "max": 200,
        "step": 10,
        "default": 100
    },
    "top_p": {
        "min": 0.1,
        "max": 1.0,
        "step": 0.05,
        "default": 0.9
    },
    "top_k": {
        "min": 1,
        "max": 100,
        "step": 5,
        "default": 50
    },
    "repetition_penalty": {
        "min": 1.0,
        "max": 1.5,
        "step": 0.05,
        "default": 1.1
    }
}

# UI text and messages
UI_MESSAGES = {
    "welcome_title": "🤖 AI Chatbot Application",
    "welcome_description": """
    A powerful chatbot powered by Hugging Face Transformers with support for multiple models,
    streaming responses, and conversation memory.
    """,
    "model_loaded_success": "✅ {model_name} loaded successfully!",
    "model_loaded_failed": "❌ Failed to load {model_name}",
    "no_model_loaded": "Please load a model first!",
    "memory_cleared": "Memory cleared!",
    "ready_to_chat": "Ready to chat! Select a model to begin.",
    "placeholder_message": "Type your message here...",
    "send_button": "Send",
    "clear_button": "Clear Conversation",
    "clear_memory_button": "Clear Memory",
    "load_model_button": "Load Model"
}

# Error messages
ERROR_MESSAGES = {
    "model_not_found": "Model not found in available models",
    "model_load_failed": "Failed to load model: {error}",
    "generation_failed": "Error generating response: {error}",
    "memory_error": "Memory error: {error}",
    "tokenization_error": "Tokenization error: {error}"
}

# System requirements and recommendations
SYSTEM_REQUIREMENTS = {
    "minimum_ram": "4GB",
    "recommended_ram": "8GB+",
    "minimum_vram": "0GB (CPU only)",
    "recommended_vram": "4GB+",
    "storage_space": "2-5GB",
    "python_version": "3.8+"
}

# Performance optimization settings
PERFORMANCE_CONFIG = {
    "use_half_precision": True,  # Use float16 on GPU
    "enable_attention_slicing": True,  # Reduce memory usage
    "enable_cpu_offload": False,  # Offload to CPU if needed
    "max_batch_size": 1,  # Process one message at a time
    "cache_models": True,  # Keep models in memory
    "auto_clear_cache": True  # Clear cache when switching models
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",  # DEBUG, INFO, WARNING, ERROR
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_to_file": False,
    "log_file": "chatbot.log"
}

# Export all configurations
__all__ = [
    "AppConfig",
    "AVAILABLE_MODELS", 
    "PARAMETER_RANGES",
    "UI_MESSAGES",
    "ERROR_MESSAGES",
    "SYSTEM_REQUIREMENTS",
    "PERFORMANCE_CONFIG",
    "LOGGING_CONFIG"
]
