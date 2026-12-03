#!/usr/bin/env python3
"""
Command-line chat application for testing UI-TARS server
Supports multi-turn conversations with image history
"""

import os
import sys
import base64
import argparse
import json
from io import BytesIO
from typing import List, Dict, Optional
import time

from PIL import Image
from openai import OpenAI
import numpy as np

def pil_to_base64(image):
    """Convert PIL image to base64 string"""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def load_image(image_path: str) -> Image.Image:
    """Load an image from file path"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    return Image.open(image_path).convert("RGB")

class UITARSChat:
    def __init__(
        self, 
        base_url: str = "http://localhost:9000/v1",
        model: str = "ui-tars",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        history_n: int = 5
    ):
        """Initialize the chat client"""
        self.client = OpenAI(
            base_url=base_url,
            api_key="empty"  # Local server doesn't need API key
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.history_n = history_n
        
        # Chat history
        self.messages = []
        self.images = []
        
        print(f"🤖 Connected to UI-TARS server at {base_url}")
        print(f"📊 Model: {model}, Temperature: {temperature}, Max tokens: {max_tokens}")
        print(f"🔄 History window: {history_n} turns")
        print("-" * 60)
    
    def add_image(self, image_path: str) -> None:
        """Add an image to the conversation"""
        try:
            image = load_image(image_path)
            self.images.append(image)
            print(f"✅ Added image: {image_path} ({image.width}x{image.height})")
        except Exception as e:
            print(f"❌ Error loading image: {e}")
    
    def build_messages(self, user_input: str) -> List[Dict]:
        """Build the messages array for the API call"""
        messages = []
        
        # Always include system message first (required by vLLM)
        messages.append({
            "role": "system",
            "content": "You are a helpful assistant that can analyze images and answer questions."
        })
        
        # Add conversation history (keeping only last history_n turns)
        history_start = max(0, len(self.messages) - self.history_n * 2)
        for msg in self.messages[history_start:]:
            # Convert to simple format if needed
            if isinstance(msg["content"], list):
                # Keep structured format for history
                messages.append(msg)
            else:
                messages.append(msg)
        
        # Add current user message
        if self.images:
            # Use structured format when images are present
            user_content = [{"type": "text", "text": user_input}]
            
            # Add images if any
            for image in self.images[-self.history_n:]:  # Only send last N images
                encoded_string = pil_to_base64(image)
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded_string}"}
                })
            
            messages.append({
                "role": "user",
                "content": user_content
            })
        else:
            # Use simple format for text-only messages
            messages.append({
                "role": "user",
                "content": user_input
            })
        
        return messages
    
    def chat(self, user_input: str) -> str:
        """Send a message and get response"""
        try:
            # Build messages
            messages = self.build_messages(user_input)
            
            # Debug: Print exact messages being sent
            print(f"📤 Debug - Sending messages: {json.dumps(messages, indent=2)}")
            
            # Make API call
            print("🔄 Sending to server...")
            start_time = time.time()
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                frequency_penalty=0.0,
                presence_penalty=0.0
            )
            
            elapsed = time.time() - start_time
            print(f"⏱️  Response time: {elapsed:.2f}s")
            
            # Extract response
            assistant_response = response.choices[0].message.content
            
            # Update conversation history (use simple format for text-only)
            if self.images:
                self.messages.append({
                    "role": "user",
                    "content": [{"type": "text", "text": user_input}]
                })
            else:
                self.messages.append({
                    "role": "user",
                    "content": user_input
                })
            
            self.messages.append({
                "role": "assistant",
                "content": assistant_response
            })
            
            return assistant_response
            
        except Exception as e:
            return f"❌ Error: {e}"
    
    def clear_history(self):
        """Clear conversation history"""
        self.messages = []
        self.images = []
        print("🗑️  Conversation history cleared")
    
    def show_stats(self):
        """Show current session statistics"""
        print("\n📊 Session Statistics:")
        print(f"  Messages: {len(self.messages)}")
        print(f"  Images: {len(self.images)}")
        print(f"  Server: {self.client.base_url}")
        print(f"  Model: {self.model}")

def main():
    parser = argparse.ArgumentParser(description="UI-TARS Chat CLI")
    parser.add_argument("--server", default="http://localhost/v1", help="Server URL")
    parser.add_argument("--port", default=9000, type=int, help="Server port (overrides URL)")
    parser.add_argument("--model", default="ui-tars", help="Model name")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for generation")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max tokens to generate")
    parser.add_argument("--history", type=int, default=5, help="Number of turns to keep in history")
    
    args = parser.parse_args()
    
    # Override server URL if port is specified
    if args.port:
        args.server = f"http://localhost:{args.port}/v1"
    
    # Initialize chat client
    chat = UITARSChat(
        base_url=args.server,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        history_n=args.history
    )
    
    print("\n🎮 UI-TARS Chat Interface")
    print("=" * 60)
    print("Commands:")
    print("  /image <path>  - Add an image to the conversation")
    print("  /clear         - Clear conversation history")
    print("  /stats         - Show session statistics")
    print("  /help          - Show this help message")
    print("  /quit or /exit - Exit the chat")
    print("=" * 60)
    print("\nType your message and press Enter to chat!\n")
    
    while True:
        try:
            # Get user input
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.startswith("/"):
                cmd_parts = user_input.split(maxsplit=1)
                cmd = cmd_parts[0].lower()
                
                if cmd in ["/quit", "/exit"]:
                    print("👋 Goodbye!")
                    break
                
                elif cmd == "/clear":
                    chat.clear_history()
                
                elif cmd == "/stats":
                    chat.show_stats()
                
                elif cmd == "/help":
                    print("\n📖 Commands:")
                    print("  /image <path>  - Add an image to the conversation")
                    print("  /clear         - Clear conversation history")
                    print("  /stats         - Show session statistics")
                    print("  /help          - Show this help message")
                    print("  /quit or /exit - Exit the chat")
                
                elif cmd == "/image":
                    if len(cmd_parts) > 1:
                        image_path = cmd_parts[1]
                        chat.add_image(image_path)
                    else:
                        print("❌ Usage: /image <path>")
                
                else:
                    print(f"❌ Unknown command: {cmd}")
                
                continue
            
            # Send message and get response
            response = chat.chat(user_input)
            
            # Display response
            print(f"\n🤖 UI-TARS: {response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
