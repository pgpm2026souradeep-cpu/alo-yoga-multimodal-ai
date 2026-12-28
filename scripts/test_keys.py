"""Quick test to verify all API keys work before running the full pipeline."""
import os
from dotenv import load_dotenv
load_dotenv()

def test_gemini():
    from google import genai
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("❌ GEMINI_API_KEY not set")
        return
    try:
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model="models/gemini-3.6-flash",
            contents="Say 'Gemini OK' and nothing else."
        )
        print(f"✅ Gemini: {resp.text.strip()}")
    except Exception as e:
        print(f"❌ Gemini error: {e}")

def test_youtube():
    import requests
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        print("❌ YOUTUBE_API_KEY not set")
        return
    resp = requests.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={"part": "snippet", "q": "alo yoga", "maxResults": 1, "key": key},
        timeout=10
    )
    if resp.status_code == 200:
        print("✅ YouTube API: OK")
    else:
        print(f"❌ YouTube API error {resp.status_code}: {resp.json().get('error', {}).get('message', '')}")

def test_apify():
    from apify_client import ApifyClient
    token = os.getenv("APIFY_API_TOKEN")
    if not token:
        print("❌ APIFY_API_TOKEN not set")
        return
    try:
        client = ApifyClient(token)
        me = client.user("me").get()
        # apify-client 3.x returns Pydantic object — use attribute access
        username = getattr(me, "username", None) or getattr(me, "id", "unknown")
        print(f"✅ Apify: logged in as {username}")
    except Exception as e:
        print(f"❌ Apify error: {e}")

if __name__ == "__main__":
    print("Testing API keys...\n")
    test_gemini()
    test_youtube()
    test_apify()
