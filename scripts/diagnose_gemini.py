"""Diagnose Gemini API issues by making a raw HTTP request and showing full error."""
import os, requests, json
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

key = os.getenv("GEMINI_API_KEY")
print(f"Key prefix: {key[:10]}...\n")

# Test 1: text-only generation (no image)
print("── Test 1: Text-only generateContent ──")
url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
payload = {"contents": [{"parts": [{"text": "Say 'API works' and nothing else."}]}]}
resp = requests.post(url, json=payload, timeout=15)
print(f"Status: {resp.status_code}")
print(f"Response: {resp.text[:600]}\n")

# Test 2: try v1 instead of v1beta
print("── Test 2: v1 endpoint ──")
url2 = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={key}"
resp2 = requests.post(url2, json=payload, timeout=15)
print(f"Status: {resp2.status_code}")
print(f"Response: {resp2.text[:600]}\n")

# Test 3: gemini-flash-latest alias
print("── Test 3: gemini-flash-latest ──")
url3 = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={key}"
resp3 = requests.post(url3, json=payload, timeout=15)
print(f"Status: {resp3.status_code}")
print(f"Response: {resp3.text[:600]}\n")

# Test 4: gemini-3.6-flash (recommended by API error)
print("── Test 4: gemini-3.6-flash ──")
url4 = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent?key={key}"
resp4 = requests.post(url4, json=payload, timeout=15)
print(f"Status: {resp4.status_code}")
print(f"Response: {resp4.text[:600]}\n")
