#!/usr/bin/env python3
"""
Launcher script for the AI Chatbot Application

This script provides an easy way to launch the chatbot with different configurations
and handles common setup tasks.
"""

import argparse
import sys
import os
from pathlib import Path

# Add current directory to path to import our modules
sys.path.insert(0, str(Path(__file__).parent))

from chatbot_app import ChatbotInterface
from config import AppConfig, AVAILABLE_MODELS


def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'torch', 'transformers', 'gradio', 'accelerate'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nPlease install them using:")
        print("pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed")
    return True


def check_system_requirements():
    """Check system requirements and provide recommendations"""
    import torch
    
    print("\n🔍 System Check:")
    print("-" * 30)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✅ GPU: {gpu_name} ({gpu_memory:.1f}GB VRAM)")
        print(f"   Available GPUs: {gpu_count}")
    else:
        print("⚠️  GPU: Not available (will use CPU)")
        print("   For better performance, consider using a GPU")
    
    # Check Python version
    python_version = sys.version_info
    if python_version >= (3, 8):
        print(f"✅ Python: {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print(f"❌ Python: {python_version.major}.{python_version.minor}.{python_version.micro}")
        print("   Python 3.8+ is required")
        return False
    
    # Check available models
    print(f"✅ Available models: {len(AVAILABLE_MODELS)}")
    for model_name, config in AVAILABLE_MODELS.items():
        status = "🌟" if config.get("recommended") else "📦"
        print(f"   {status} {model_name}")
    
    return True


def launch_chatbot(args):
    """Launch the chatbot with specified arguments"""
    print(f"\n🚀 Launching AI Chatbot Application...")
    print("=" * 50)
    
    # Create configuration
    config = AppConfig()
    
    # Override with command line arguments
    if args.host:
        config.SERVER_HOST = args.host
    if args.port:
        config.SERVER_PORT = args.port
    if args.share:
        config.SHARE_PUBLIC = True
    if args.debug:
        config.DEBUG_MODE = True
    
    # Create and launch interface
    chatbot_interface = ChatbotInterface()
    
    print(f"🌐 Server: http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    if config.SHARE_PUBLIC:
        print("🔗 Public sharing: Enabled")
    print(f"🐛 Debug mode: {'Enabled' if config.DEBUG_MODE else 'Disabled'}")
    print(f"🤖 Default model: {config.DEFAULT_MODEL}")
    
    print("\n💡 Tips:")
    print("   - Select a model from the dropdown and click 'Load Model'")
    print("   - Adjust parameters using the sliders")
    print("   - Enable streaming for real-time responses")
    print("   - Press Ctrl+C to stop the server")
    
    print("\n" + "=" * 50)
    
    try:
        chatbot_interface.launch(
            server_name=config.SERVER_HOST,
            server_port=config.SERVER_PORT,
            share=config.SHARE_PUBLIC,
            debug=config.DEBUG_MODE,
            show_error=True,
            quiet=False
        )
    except KeyboardInterrupt:
        print("\n\n⏹️  Server stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching server: {str(e)}")
        return False
    
    return True


def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(
        description="AI Chatbot Application Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python launch.py                    # Launch with default settings
  python launch.py --port 8080        # Launch on port 8080
  python launch.py --share            # Enable public sharing
  python launch.py --host 127.0.0.1   # Bind to localhost only
  python launch.py --check-only       # Only check system requirements
        """
    )
    
    parser.add_argument(
        "--host", 
        type=str, 
        help="Host to bind the server to (default: 0.0.0.0)"
    )
    
    parser.add_argument(
        "--port", 
        type=int, 
        help="Port to run the server on (default: 7860)"
    )
    
    parser.add_argument(
        "--share", 
        action="store_true", 
        help="Enable public sharing (creates public URL)"
    )
    
    parser.add_argument(
        "--debug", 
        action="store_true", 
        help="Enable debug mode"
    )
    
    parser.add_argument(
        "--check-only", 
        action="store_true", 
        help="Only check system requirements and exit"
    )
    
    parser.add_argument(
        "--skip-checks", 
        action="store_true", 
        help="Skip dependency and system checks"
    )
    
    args = parser.parse_args()
    
    print("🤖 AI Chatbot Application Launcher")
    print("=" * 40)
    
    # Run checks unless skipped
    if not args.skip_checks:
        if not check_dependencies():
            return 1
        
        if not check_system_requirements():
            return 1
    
    # Exit if only checking
    if args.check_only:
        print("\n✅ System check completed successfully!")
        return 0
    
    # Launch the application
    if launch_chatbot(args):
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
