import os
import requests
from dotenv import load_dotenv
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"


headers = {
    "x-goog-api-key": api_key,
    "Content-Type": "application/json",
}

def ask_question(history,json_mode=False):
    body = {"contents": history}

    if json_mode:
        body["generationConfig"] = {"responseMimeType": "application/json"}

    for attempt in range(3):
        response = requests.post(url, headers=headers, json=body ,timeout=30)
      
        if response.status_code == 200:
             data = response.json()
             return data
        
        elif response.status_code == 503:
            logging.warning("Gemini busy(attempt %s of 3), waiting for 5 seconds",attempt+1)
            print(f"The server is busy {attempt + 1} of 3 completed.Waiting for 5 seconds....")
            time.sleep(5)
        else:
            logging.error("Gemini returned %s: %s",response.status_code,response.text)
            print(response.status_code,response.text)
            return None
    return None




   