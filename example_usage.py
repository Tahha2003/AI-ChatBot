"""
Example usage of the AI Chatbot Application

This script demonstrates how to use the chatbot components programmatically
without the Gradio interface.
"""

import time
from chatbot_app import ChatbotModel, ChatConfig, ConversationMemory


def example_basic_usage():
    """Basic example of using the chatbot"""
    print("🤖 Basic Chatbot Usage Example")
    print("=" * 50)
    
    # Initialize chatbot
    chatbot = ChatbotModel()
    
    # Load a model
    print("Loading BlenderBot-400M model...")
    if chatbot.load_model("BlenderBot-400M"):
        print("✅ Model loaded successfully!")
    else:
        print("❌ Failed to load model")
        return
    
    # Create configuration
    config = ChatConfig(
        temperature=0.7,
        max_length=100,
        top_p=0.9,
        top_k=50
    )
    
    # Example conversation
    messages = [
        "Hello! How are you today?",
        "What's your favorite color?",
        "Can you tell me a joke?",
        "What do you think about artificial intelligence?"
    ]
    
    print("\n💬 Starting conversation...")
    print("-" * 30)
    
    for i, message in enumerate(messages, 1):
        print(f"\n{i}. User: {message}")
        
        # Generate response
        start_time = time.time()
        response_generator = chatbot.generate_response(message, config, streaming=False)
        
        # Get the response
        response = next(response_generator)
        response_time = time.time() - start_time
        
        print(f"   Bot: {response}")
        print(f"   ⏱️  Response time: {response_time:.2f} seconds")
        
        # Add to memory
        chatbot.add_to_memory(message, response, response_time)
    
    print("\n" + "=" * 50)
    print("✅ Basic example completed!")


def example_streaming_usage():
    """Example of streaming responses"""
    print("\n🌊 Streaming Response Example")
    print("=" * 50)
    
    # Initialize chatbot
    chatbot = ChatbotModel()
    
    # Load a model
    print("Loading DialoGPT-Medium model...")
    if chatbot.load_model("DialoGPT-Medium"):
        print("✅ Model loaded successfully!")
    else:
        print("❌ Failed to load model")
        return
    
    # Create configuration
    config = ChatConfig(
        temperature=0.8,
        max_length=150,
        top_p=0.95
    )
    
    message = "Write a short story about a robot learning to paint"
    
    print(f"\nUser: {message}")
    print("Bot: ", end="", flush=True)
    
    # Generate streaming response
    start_time = time.time()
    response_generator = chatbot.generate_response(message, config, streaming=True)
    
    full_response = ""
    for partial_response in response_generator:
        # Print only the new part
        new_part = partial_response[len(full_response):]
        print(new_part, end="", flush=True)
        full_response = partial_response
    
    response_time = time.time() - start_time
    print(f"\n\n⏱️  Total response time: {response_time:.2f} seconds")
    
    # Add to memory
    chatbot.add_to_memory(message, full_response, response_time)
    
    print("\n" + "=" * 50)
    print("✅ Streaming example completed!")


def example_conversation_memory():
    """Example of conversation memory functionality"""
    print("\n🧠 Conversation Memory Example")
    print("=" * 50)
    
    # Initialize chatbot
    chatbot = ChatbotModel()
    
    # Load a model
    print("Loading BlenderBot-400M model...")
    if chatbot.load_model("BlenderBot-400M"):
        print("✅ Model loaded successfully!")
    else:
        print("❌ Failed to load model")
        return
    
    config = ChatConfig(temperature=0.7, max_length=80)
    
    # Simulate a conversation with context
    conversation = [
        "My name is Alice and I love painting.",
        "What's your favorite painting technique?",
        "I prefer watercolors. What about you?",
        "Do you remember my name?"
    ]
    
    print("\n💬 Context-aware conversation:")
    print("-" * 30)
    
    for i, message in enumerate(conversation, 1):
        print(f"\n{i}. User: {message}")
        
        # Generate response
        response_generator = chatbot.generate_response(message, config, streaming=False)
        response = next(response_generator)
        
        print(f"   Bot: {response}")
        
        # Add to memory
        chatbot.add_to_memory(message, response, 1.0)
    
    # Show conversation history
    print("\n📚 Conversation History:")
    print("-" * 30)
    history = chatbot.get_conversation_history()
    for i, (user_msg, bot_msg) in enumerate(history, 1):
        print(f"{i}. User: {user_msg}")
        print(f"   Bot: {bot_msg}")
    
    print("\n" + "=" * 50)
    print("✅ Memory example completed!")


def example_model_comparison():
    """Example of comparing different models"""
    print("\n🔄 Model Comparison Example")
    print("=" * 50)
    
    # Test message
    test_message = "What is the meaning of life?"
    
    # Models to compare
    models_to_test = ["BlenderBot-400M", "DialoGPT-Medium", "DialoGPT-Small"]
    
    config = ChatConfig(temperature=0.7, max_length=100)
    
    for model_name in models_to_test:
        print(f"\n🤖 Testing {model_name}")
        print("-" * 30)
        
        # Initialize new chatbot for each model
        chatbot = ChatbotModel()
        
        if chatbot.load_model(model_name):
            print(f"✅ {model_name} loaded")
            
            # Generate response
            start_time = time.time()
            response_generator = chatbot.generate_response(test_message, config, streaming=False)
            response = next(response_generator)
            response_time = time.time() - start_time
            
            print(f"User: {test_message}")
            print(f"Bot: {response}")
            print(f"⏱️  Response time: {response_time:.2f} seconds")
            
        else:
            print(f"❌ Failed to load {model_name}")
        
        # Clean up
        del chatbot
    
    print("\n" + "=" * 50)
    print("✅ Model comparison completed!")


def example_error_handling():
    """Example of error handling"""
    print("\n⚠️  Error Handling Example")
    print("=" * 50)
    
    chatbot = ChatbotModel()
    
    # Try to generate response without loading model
    print("Testing response without loaded model...")
    config = ChatConfig()
    response_generator = chatbot.generate_response("Hello", config, streaming=False)
    response = next(response_generator)
    print(f"Response: {response}")
    
    # Try to load invalid model
    print("\nTesting invalid model loading...")
    if chatbot.load_model("Invalid-Model"):
        print("Unexpected: Invalid model loaded")
    else:
        print("✅ Correctly handled invalid model")
    
    print("\n" + "=" * 50)
    print("✅ Error handling example completed!")


def main():
    """Run all examples"""
    print("🚀 AI Chatbot Application - Usage Examples")
    print("=" * 60)
    
    try:
        # Run examples
        example_basic_usage()
        example_streaming_usage()
        example_conversation_memory()
        example_model_comparison()
        example_error_handling()
        
        print("\n🎉 All examples completed successfully!")
        print("\nTo run the full Gradio interface, use:")
        print("python chatbot_app.py")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Examples interrupted by user")
    except Exception as e:
        print(f"\n❌ Error running examples: {str(e)}")


if __name__ == "__main__":
    main()
