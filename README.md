# 🤖 AI Chatbot Application

A complete AI chatbot application built with Hugging Face Transformers and Gradio, featuring multiple model support, streaming responses, conversation memory, and a beautiful web interface.

## ✨ Features

- **Multiple Model Support**: Choose from BlenderBot-400M, DialoGPT-Medium, and DialoGPT-Small
- **Streaming Responses**: Real-time response generation with typing effect
- **Conversation Memory**: Tracks last 10 conversation exchanges
- **Configurable Parameters**: Adjust temperature, max length, top-p, top-k
- **Beautiful UI**: Modern Gradio interface with responsive design
- **Error Handling**: Robust error handling and recovery
- **Response Timing**: Track response generation time
- **Memory Management**: Efficient GPU memory usage
- **Type Hints**: Full type annotations for better code quality
- **Windows Compatible**: Optimized for Windows systems with proper path handling

## 🚀 Quick Start

### Installation

1. **Clone or download the project files**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python chatbot_app.py
   ```

4. **Open your browser** and navigate to `http://localhost:7860`

### Alternative: Use the Launcher (Recommended)

```bash
python launch.py
```

The launcher provides:
- System requirement checks
- Better error handling
- Helpful tips and status messages

### First Time Setup

1. **Select a model** from the dropdown (recommended: BlenderBot-400M)
2. **Click "Load Model"** to download and initialize the model
3. **Wait for download** (first time only - may take a few minutes)
4. **Start chatting!** Type your message and press Enter or click Send

## 🎯 How to Use the Interface

### Step-by-Step Guide:

1. **Load a Model**:
   - Select "BlenderBot-400M" from the dropdown
   - Click "Load Model" button
   - Wait for the success message

2. **Start Chatting**:
   - Type your message in the text box
   - Press Enter or click "Send"
   - Watch the AI respond!

3. **Adjust Settings** (Optional):
   - **Temperature**: 0.7 (balanced), 0.5 (focused), 1.0+ (creative)
   - **Max Length**: 100 (recommended)
   - **Enable Streaming**: For real-time word-by-word responses

4. **Clear Options**:
   - **Clear Conversation**: Clears the chat display
   - **Clear Memory**: Resets the AI's memory of past conversations

## 🎛️ Configuration Options

### Model Selection
- **BlenderBot-400M**: Facebook's conversational AI (recommended for general chat)
- **DialoGPT-Medium**: Microsoft's GPT-based model (good for creative responses)
- **DialoGPT-Small**: Lighter version of DialoGPT (faster, less resource-intensive)

### Parameters
- **Temperature** (0.1-2.0): Controls randomness
  - Lower values (0.1-0.5): More focused, deterministic responses
  - Higher values (1.0-2.0): More creative, diverse responses
- **Max Length** (20-200): Maximum number of tokens in response
- **Top-p** (0.1-1.0): Nucleus sampling parameter
- **Top-k** (1-100): Top-k sampling parameter

### Streaming
- **Enable Streaming**: Shows response as it's generated word by word
- **Disable Streaming**: Shows complete response at once

## 💡 Usage Examples

### Basic Conversation
```
User: Hello! How are you today?
Bot: Hello! I'm doing well, thank you for asking. How are you doing today? Is there anything I can help you with?
```

### Creative Writing
```
User: Write a short story about a robot learning to paint
Bot: [Creative response about a robot discovering art]
```

### Technical Questions
```
User: Explain how neural networks work
Bot: [Educational explanation of neural networks]
```

## 🏗️ Architecture

### Core Components

1. **ChatbotModel**: Handles model loading and response generation
2. **ConversationMemory**: Manages conversation history and context
3. **ChatConfig**: Configuration dataclass for model parameters
4. **ChatbotInterface**: Gradio UI implementation

### Model Support

The application supports two types of models:

1. **BlenderBot Models**: 
   - Uses `BlenderbotTokenizer` and `BlenderbotForConditionalGeneration`
   - Optimized for conversational AI
   - Better context understanding

2. **DialoGPT Models**:
   - Uses `AutoTokenizer` and `AutoModelForCausalLM`
   - GPT-based architecture
   - Good for creative and diverse responses

## 🔧 Advanced Usage

### Custom Model Integration

To add a new model, modify the `available_models` dictionary in `ChatbotModel.__init__()`:

```python
self.available_models = {
    "Your-Model-Name": {
        "model_id": "huggingface/model-id",
        "type": "gpt",  # or "blenderbot"
        "description": "Your model description"
    }
}
```

### Memory Management

The application automatically manages GPU memory:
- Clears previous models before loading new ones
- Uses appropriate data types (float16 on GPU, float32 on CPU)
- Implements conversation context limits

### Error Handling

The application includes comprehensive error handling:
- Model loading failures
- Generation errors
- Memory issues
- Network connectivity problems

## 📊 Performance Tips

### For Better Performance:
1. **Use GPU**: Ensure CUDA is available for faster inference
2. **Choose appropriate model size**: DialoGPT-Small for speed, BlenderBot-400M for quality
3. **Adjust parameters**: Lower temperature for faster, more focused responses
4. **Limit context**: The app automatically limits conversation context

### For Better Quality:
1. **Use BlenderBot-400M**: Generally produces higher quality responses
2. **Enable streaming**: Better user experience
3. **Adjust temperature**: 0.7-0.9 for balanced creativity and coherence
4. **Provide context**: The app maintains conversation history for context-aware responses

## 🐛 Troubleshooting

### Common Issues

1. **"No model loaded" error**:
   - Select a model from the dropdown
   - Click "Load Model" button
   - Wait for the model to download (first time only)

2. **"This site can't be reached" error**:
   - Make sure you're accessing `http://localhost:7860` (not `0.0.0.0:7860`)
   - Check that the server is running in your terminal
   - Try refreshing the page

3. **Out of memory errors**:
   - Use DialoGPT-Small instead of larger models
   - Close other applications using GPU memory
   - Restart the application

4. **Slow responses**:
   - Ensure you're using GPU (check status display)
   - Reduce max_length parameter
   - Use DialoGPT-Small for faster responses

5. **Model download issues**:
   - Check internet connection
   - Ensure you have enough disk space (2-5GB)
   - Try a different model

6. **Windows Long Path Error**:
   - The optional `flash-attn` package has been removed from main requirements
   - The chatbot works perfectly without it
   - See `INSTALL_WINDOWS.md` for advanced installation options

### System Requirements

- **Minimum**: 4GB RAM, CPU-only inference
- **Recommended**: 8GB+ RAM, NVIDIA GPU with 4GB+ VRAM
- **Storage**: 2-5GB for model downloads
- **Python**: 3.8 or higher
- **OS**: Windows 10/11, macOS, or Linux

## 🔒 Security Notes

- The application runs locally on your machine
- No data is sent to external servers (except for initial model downloads)
- Conversation history is stored only in memory
- Use appropriate firewall settings if exposing to network

## 📝 License

This project is provided as-is for educational and development purposes. Please respect the licenses of the underlying models and libraries.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the application.

## 📚 Dependencies

### Core Dependencies (Required)
- **torch**: PyTorch for model inference
- **transformers**: Hugging Face transformers library
- **gradio**: Web interface framework
- **accelerate**: Model acceleration utilities
- **sentencepiece**: Tokenization for some models
- **numpy, pandas, tqdm, requests**: Utility libraries

### Optional Dependencies
- **flash-attn**: Faster attention computation (requires Windows Long Path support)
- **bitsandbytes**: Model quantization for lower memory usage

See `requirements-optional.txt` for optional packages.

## 🎯 Future Enhancements

Potential improvements for future versions:
- Support for more model types (T5, BART, etc.)
- Voice input/output capabilities
- Multi-language support
- Model fine-tuning interface
- Conversation export/import
- API endpoint for external integration
- Docker containerization
- Model quantization for lower memory usage

## 📁 Project Files

- **`chatbot_app.py`** - Main application file
- **`requirements.txt`** - Core dependencies
- **`requirements-optional.txt`** - Optional performance packages
- **`launch.py`** - Launcher script with system checks
- **`config.py`** - Configuration settings
- **`example_usage.py`** - Example usage scripts
- **`README.md`** - This documentation
- **`INSTALL_WINDOWS.md`** - Windows-specific installation guide

## 🎉 Getting Started

1. **Install**: `pip install -r requirements.txt`
2. **Run**: `python chatbot_app.py`
3. **Open**: `http://localhost:7860`
4. **Load Model**: Select BlenderBot-400M and click "Load Model"
5. **Chat**: Type your message and press Enter!

---

**Happy Chatting! 🤖💬**
