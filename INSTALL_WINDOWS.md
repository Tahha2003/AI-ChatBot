# Windows Installation Guide

This guide helps you install the AI Chatbot Application on Windows systems.

## 🚀 Quick Installation

### Method 1: Standard Installation (Recommended)

1. **Open Command Prompt or PowerShell as Administrator**

2. **Install core dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```cmd
   python chatbot_app.py
   ```

### Method 2: Using the Launcher (Recommended)

1. **Install dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

2. **Run with system checks**:
   ```cmd
   python launch.py
   ```

## ⚠️ Troubleshooting Common Issues

### Issue 1: Long Path Error (flash-attn)

**Error**: `OSError: [Errno 2] No such file or directory` with very long paths

**Solution**: The `flash-attn` package has been moved to optional dependencies. The chatbot works perfectly without it.

**If you want flash-attn for better performance**:

1. **Enable Windows Long Path Support**:
   - Open Registry Editor (regedit)
   - Navigate to: `HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem`
   - Set `LongPathsEnabled` to `1`
   - Restart your computer

2. **Install flash-attn separately**:
   ```cmd
   pip install flash-attn --no-build-isolation
   ```

### Issue 2: CUDA/GPU Issues

**If you don't have a GPU**:
- The application will automatically use CPU
- Performance will be slower but fully functional

**If you have an NVIDIA GPU**:
- Install CUDA toolkit from NVIDIA's website
- Install PyTorch with CUDA support:
  ```cmd
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  ```

### Issue 3: Memory Issues

**If you get out of memory errors**:
- Use DialoGPT-Small instead of larger models
- Close other applications
- Reduce max_length parameter in the UI

### Issue 4: Model Download Issues

**If models fail to download**:
- Check your internet connection
- Ensure you have enough disk space (2-5GB)
- Try downloading models manually:
  ```python
  from transformers import AutoTokenizer, AutoModelForCausalLM
  tokenizer = AutoTokenizer.from_pretrained("facebook/blenderbot-400M-distill")
  model = AutoModelForCausalLM.from_pretrained("facebook/blenderbot-400M-distill")
  ```

## 🔧 Alternative Installation Methods

### Using Conda

1. **Create a new environment**:
   ```cmd
   conda create -n chatbot python=3.9
   conda activate chatbot
   ```

2. **Install PyTorch**:
   ```cmd
   conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
   ```

3. **Install other dependencies**:
   ```cmd
   pip install transformers gradio accelerate sentencepiece protobuf numpy pandas tqdm requests
   ```

### Using Virtual Environment

1. **Create virtual environment**:
   ```cmd
   python -m venv chatbot_env
   chatbot_env\Scripts\activate
   ```

2. **Install dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

## 🎯 System Requirements

### Minimum Requirements:
- **OS**: Windows 10/11
- **RAM**: 4GB
- **Storage**: 5GB free space
- **Python**: 3.8 or higher

### Recommended Requirements:
- **OS**: Windows 10/11
- **RAM**: 8GB+
- **GPU**: NVIDIA GPU with 4GB+ VRAM
- **Storage**: 10GB free space
- **Python**: 3.9 or higher

## 🚀 First Run

1. **Launch the application**:
   ```cmd
   python chatbot_app.py
   ```

2. **Open your browser** to `http://localhost:7860`

3. **Select a model** (recommended: BlenderBot-400M)

4. **Click "Load Model"** and wait for download

5. **Start chatting!**

## 📞 Getting Help

If you encounter issues:

1. **Check the console output** for error messages
2. **Try the launcher with system checks**:
   ```cmd
   python launch.py --check-only
   ```
3. **Run the example script** to test components:
   ```cmd
   python example_usage.py
   ```

## 🎉 Success!

Once installed, you should see:
- A web interface at `http://localhost:7860`
- Model selection dropdown
- Parameter adjustment sliders
- Chat interface ready for conversation

Happy chatting! 🤖💬
