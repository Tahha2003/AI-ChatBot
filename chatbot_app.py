"""
AI Chatbot Application using Hugging Face Transformers and Gradio

This application provides a complete chatbot interface with:
- Multiple model support (BlenderBot, DialoGPT)
- Streaming and non-streaming responses
- Conversation history tracking
- Configurable parameters
- Real-time response timing
- Error handling and recovery

Author: AI Assistant
Version: 1.0.0
"""

import time
import logging
from typing import List, Tuple, Optional, Dict, Any, Generator
from dataclasses import dataclass
from collections import deque
import warnings

import torch
import gradio as gr
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BlenderbotTokenizer, 
    BlenderbotForConditionalGeneration,
    pipeline
)
import numpy as np

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ChatConfig:
    """Configuration class for chatbot parameters"""
    temperature: float = 0.7
    max_length: int = 100
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    pad_token_id: Optional[int] = None


@dataclass
class ConversationEntry:
    """Single conversation entry"""
    user_message: str
    bot_response: str
    timestamp: float
    response_time: float


class ConversationMemory:
    """Manages conversation history with efficient memory usage"""
    
    def __init__(self, max_entries: int = 10):
        self.max_entries = max_entries
        self.conversations: deque = deque(maxlen=max_entries)
        self.current_context: List[str] = []
    
    def add_exchange(self, user_msg: str, bot_msg: str, response_time: float) -> None:
        """Add a new conversation exchange"""
        entry = ConversationEntry(
            user_message=user_msg,
            bot_response=bot_msg,
            timestamp=time.time(),
            response_time=response_time
        )
        self.conversations.append(entry)
        
        # Update context for models that need it
        self.current_context.extend([user_msg, bot_msg])
        if len(self.current_context) > 20:  # Keep last 20 messages
            self.current_context = self.current_context[-20:]
    
    def get_context(self) -> str:
        """Get formatted context for conversation-aware models"""
        if not self.current_context:
            return ""
        
        context_parts = []
        for i in range(0, len(self.current_context), 2):
            if i + 1 < len(self.current_context):
                context_parts.append(f"Human: {self.current_context[i]}")
                context_parts.append(f"Assistant: {self.current_context[i+1]}")
        
        return "\n".join(context_parts[-10:])  # Last 10 exchanges
    
    def clear(self) -> None:
        """Clear all conversation history"""
        self.conversations.clear()
        self.current_context.clear()
    
    def get_history(self) -> List[Tuple[str, str]]:
        """Get conversation history in Gradio format"""
        return [(entry.user_message, entry.bot_response) for entry in self.conversations]


class ChatbotModel:
    """Main chatbot model handler with support for multiple model types"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_name = None
        self.model_type = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.conversation_memory = ConversationMemory()
        
        # Available models configuration
        self.available_models = {
            "BlenderBot-400M": {
                "model_id": "facebook/blenderbot-400M-distill",
                "type": "blenderbot",
                "description": "Facebook's conversational AI model"
            },
            "DialoGPT-Medium": {
                "model_id": "microsoft/DialoGPT-medium", 
                "type": "gpt",
                "description": "Microsoft's conversational GPT model"
            },
            "DialoGPT-Small": {
                "model_id": "microsoft/DialoGPT-small",
                "type": "gpt", 
                "description": "Lighter version of DialoGPT"
            }
        }
    
    def load_model(self, model_name: str) -> bool:
        """Load a specific model with error handling"""
        try:
            if model_name not in self.available_models:
                raise ValueError(f"Model {model_name} not available")
            
            model_config = self.available_models[model_name]
            model_id = model_config["model_id"]
            model_type = model_config["type"]
            
            logger.info(f"Loading model: {model_name} ({model_id})")
            
            # Clear previous model from memory
            if self.model is not None:
                del self.model
                del self.tokenizer
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            if model_type == "blenderbot":
                self._load_blenderbot(model_id)
            elif model_type == "gpt":
                self._load_dialogpt(model_id)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            self.model_name = model_name
            self.model_type = model_type
            
            logger.info(f"Successfully loaded {model_name} on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            return False
    
    def _load_blenderbot(self, model_id: str) -> None:
        """Load BlenderBot model"""
        self.tokenizer = BlenderbotTokenizer.from_pretrained(model_id)
        self.model = BlenderbotForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
    
    def _load_dialogpt(self, model_id: str) -> None:
        """Load DialoGPT model"""
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        
        # Set pad token for DialoGPT
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_response(
        self, 
        user_input: str, 
        config: ChatConfig,
        streaming: bool = False
    ) -> Generator[str, None, None]:
        """Generate chatbot response with optional streaming"""
        
        if self.model is None or self.tokenizer is None:
            yield "Error: No model loaded. Please select a model first."
            return
        
        start_time = time.time()
        
        try:
            if self.model_type == "blenderbot":
                yield from self._generate_blenderbot_response(user_input, config, streaming)
            elif self.model_type == "gpt":
                yield from self._generate_dialogpt_response(user_input, config, streaming)
            else:
                yield "Error: Unsupported model type"
                return
                
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            yield f"Error: {str(e)}"
            return
        
        response_time = time.time() - start_time
        logger.info(f"Response generated in {response_time:.2f} seconds")
    
    def _generate_blenderbot_response(
        self, 
        user_input: str, 
        config: ChatConfig,
        streaming: bool
    ) -> Generator[str, None, None]:
        """Generate response using BlenderBot"""
        # Prepare input
        inputs = self.tokenizer(
            user_input, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        ).to(self.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=config.max_length,
                temperature=config.temperature,
                do_sample=config.do_sample,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Clean up response (remove input text)
        if user_input.lower() in response.lower():
            response = response.replace(user_input, "").strip()
        
        if streaming:
            # Simulate streaming by yielding words
            words = response.split()
            for i, word in enumerate(words):
                yield " ".join(words[:i+1])
                time.sleep(0.05)  # Small delay for streaming effect
        else:
            yield response
    
    def _generate_dialogpt_response(
        self, 
        user_input: str, 
        config: ChatConfig,
        streaming: bool
    ) -> Generator[str, None, None]:
        """Generate response using DialoGPT"""
        # Get conversation context
        context = self.conversation_memory.get_context()
        
        # Prepare input with context
        if context:
            full_input = f"{context}\nHuman: {user_input}\nAssistant:"
        else:
            full_input = f"Human: {user_input}\nAssistant:"
        
        # Tokenize input
        inputs = self.tokenizer.encode(
            full_input, 
            return_tensors="pt", 
            truncation=True, 
            max_length=1024
        ).to(self.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=inputs.shape[1] + config.max_length,
                temperature=config.temperature,
                do_sample=config.do_sample,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the assistant's response
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        
        if streaming:
            # Simulate streaming by yielding words
            words = response.split()
            for i, word in enumerate(words):
                yield " ".join(words[:i+1])
                time.sleep(0.05)
        else:
            yield response
    
    def add_to_memory(self, user_input: str, bot_response: str, response_time: float) -> None:
        """Add conversation to memory"""
        self.conversation_memory.add_exchange(user_input, bot_response, response_time)
    
    def clear_memory(self) -> None:
        """Clear conversation memory"""
        self.conversation_memory.clear()
    
    def get_conversation_history(self) -> List[Tuple[str, str]]:
        """Get conversation history"""
        return self.conversation_memory.get_history()


class ChatbotInterface:
    """Gradio interface for the chatbot application"""
    
    def __init__(self):
        self.chatbot = ChatbotModel()
        self.current_config = ChatConfig()
        self.interface = None
    
    def create_interface(self) -> gr.Blocks:
        """Create and configure the Gradio interface"""
        
        with gr.Blocks(
            title="AI Chatbot Application",
            theme=gr.themes.Soft(),
            css="""
            .gradio-container {
                max-width: 1200px !important;
                margin: auto !important;
            }
            .chat-message {
                padding: 10px;
                margin: 5px 0;
                border-radius: 10px;
            }
            """
        ) as interface:
            
            gr.Markdown("""
            # 🤖 AI Chatbot Application
            
            A powerful chatbot powered by Hugging Face Transformers with support for multiple models,
            streaming responses, and conversation memory.
            """)
            
            with gr.Row():
                with gr.Column(scale=3):
                    # Chat interface
                    chatbot_component = gr.Chatbot(
                        label="Conversation",
                        height=500,
                        show_label=True,
                        container=True,
                        bubble_full_width=False
                    )
                    
                    with gr.Row():
                        msg_input = gr.Textbox(
                            label="Your Message",
                            placeholder="Type your message here...",
                            lines=2,
                            scale=4
                        )
                        send_btn = gr.Button("Send", variant="primary", scale=1)
                    
                    with gr.Row():
                        clear_btn = gr.Button("Clear Conversation", variant="secondary")
                        clear_memory_btn = gr.Button("Clear Memory", variant="secondary")
                
                with gr.Column(scale=1):
                    # Model selection
                    gr.Markdown("### ⚙️ Configuration")
                    
                    model_dropdown = gr.Dropdown(
                        choices=list(self.chatbot.available_models.keys()),
                        value="BlenderBot-400M",
                        label="Select Model",
                        info="Choose the AI model to use"
                    )
                    
                    load_model_btn = gr.Button("Load Model", variant="primary")
                    
                    # Parameters
                    gr.Markdown("### 🎛️ Parameters")
                    
                    temperature_slider = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.7,
                        step=0.1,
                        label="Temperature",
                        info="Controls randomness (lower = more focused)"
                    )
                    
                    max_length_slider = gr.Slider(
                        minimum=20,
                        maximum=200,
                        value=100,
                        step=10,
                        label="Max Length",
                        info="Maximum response length"
                    )
                    
                    top_p_slider = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.9,
                        step=0.05,
                        label="Top-p",
                        info="Nucleus sampling parameter"
                    )
                    
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=100,
                        value=50,
                        step=5,
                        label="Top-k",
                        info="Top-k sampling parameter"
                    )
                    
                    # Streaming toggle
                    streaming_toggle = gr.Checkbox(
                        label="Enable Streaming",
                        value=False,
                        info="Show response as it's generated"
                    )
                    
                    # Status display
                    status_text = gr.Textbox(
                        label="Status",
                        value="Ready to chat! Select a model to begin.",
                        interactive=False,
                        lines=2
                    )
            
            # Event handlers
            def load_model(model_name: str) -> str:
                """Load the selected model"""
                if self.chatbot.load_model(model_name):
                    return f"✅ {model_name} loaded successfully!"
                else:
                    return f"❌ Failed to load {model_name}"
            
            def update_config(
                temperature: float,
                max_length: int,
                top_p: float,
                top_k: int
            ) -> None:
                """Update chatbot configuration"""
                self.current_config.temperature = temperature
                self.current_config.max_length = max_length
                self.current_config.top_p = top_p
                self.current_config.top_k = top_k
            
            def chat_response(
                message: str,
                history: List[Tuple[str, str]],
                streaming: bool
            ) -> Tuple[str, List[Tuple[str, str]]]:
                """Handle chat response generation"""
                if not message.strip():
                    return "", history
                
                if self.chatbot.model is None:
                    return "Please load a model first!", history
                
                # Generate response
                start_time = time.time()
                response_generator = self.chatbot.generate_response(
                    message, 
                    self.current_config, 
                    streaming
                )
                
                # Get the final response
                final_response = ""
                for partial_response in response_generator:
                    final_response = partial_response
                
                response_time = time.time() - start_time
                
                # Add to memory
                self.chatbot.add_to_memory(message, final_response, response_time)
                
                # Update history
                history.append((message, final_response))
                
                return "", history
            
            def clear_conversation() -> List[Tuple[str, str]]:
                """Clear the conversation display"""
                return []
            
            def clear_memory() -> str:
                """Clear conversation memory"""
                self.chatbot.clear_memory()
                return "Memory cleared!"
            
            # Connect event handlers
            load_model_btn.click(
                load_model,
                inputs=[model_dropdown],
                outputs=[status_text]
            )
            
            # Update config when parameters change
            for param in [temperature_slider, max_length_slider, top_p_slider, top_k_slider]:
                param.change(
                    update_config,
                    inputs=[temperature_slider, max_length_slider, top_p_slider, top_k_slider],
                    outputs=[]
                )
            
            # Chat functionality
            send_btn.click(
                chat_response,
                inputs=[msg_input, chatbot_component, streaming_toggle],
                outputs=[msg_input, chatbot_component]
            )
            
            msg_input.submit(
                chat_response,
                inputs=[msg_input, chatbot_component, streaming_toggle],
                outputs=[msg_input, chatbot_component]
            )
            
            clear_btn.click(
                clear_conversation,
                outputs=[chatbot_component]
            )
            
            clear_memory_btn.click(
                clear_memory,
                outputs=[status_text]
            )
        
        self.interface = interface
        return interface
    
    def launch(self, **kwargs) -> None:
        """Launch the Gradio interface"""
        if self.interface is None:
            self.create_interface()
        
        self.interface.launch(**kwargs)


def main():
    """Main function to run the chatbot application"""
    print("🚀 Starting AI Chatbot Application...")
    
    # Create and launch the interface
    chatbot_interface = ChatbotInterface()
    
    # Launch with default settings
    chatbot_interface.launch(
        server_name="127.0.0.1",  # Use localhost instead of 0.0.0.0
        server_port=7860,
        share=False,
        debug=True,
        show_error=True
    )


if __name__ == "__main__":
    main()
