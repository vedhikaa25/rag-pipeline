import requests
import os
from dotenv import load_dotenv
import time
import logging
import math
from gemini_client import ask_question
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

headers = {
    "x-goog-api-key" : api_key,
    "Content-Type" : "application/json"
}

def chunk_text(text, size ,overlap):
    if overlap >= size:
        raise ValueError("Overlap must be saller than the size")
    chunk = []
    start = 0
    diff = size - overlap
    
    while(start < len(text)):
        chunk.append(text[start : start+size])
        if start+size >= len(text):
            break
        start = start + diff
    return chunk

text = open("sample.txt", encoding="utf-8").read()
chunks = chunk_text(text, size=300, overlap=50)

def embed(text):
    body = {
        "model" : "models/gemini-embedding-001",
        "content" : {"parts" : [{"text" : text}]}
    }

    for attempt in range(3):
        response = requests.post(url, headers=headers, json=body ,timeout=30)

        if response.status_code == 200:
            return response.json()["embedding"]["values"]

        elif response.status_code == 503:
            print(f"Server is busy {attempt+1} of 3,Waiting for 5 seconds...",attempt+1)
            time.sleep(5)
        else:
            print(response.status_code,response.text)
            return None

    return None

def len(a):
    total = 0
    for x in a:
        total = total + (x*x)

    return math.sqrt(total)

def similarity(a,b):
    dot = 0
    for x, y in zip(a,b):
        dot  = dot + (x*y)
    len_a = len(a)
    len_b = len(b)
    return dot / (len_a * len_b)

st_1 = embed("How do I stop my program from crashing?")
st_2 = embed("Use try/except to handle errors")
st_3 = embed("My favourite pizza topping is mushrooms")


print(similarity(st_1,st_2))
print(similarity(st_3,st_2))
print(similarity(st_3,st_1))


print(similarity([1, 2, 3], [1, 2, 3]))   # same list
print(similarity([1, 0], [0, 1]))   


index = []
for chunk in chunks:
    vector = embed(chunk)
    if vector is None:
        print("Embedding failed for a chunk")
    index.append({"text": chunk, "vector": vector})

question = "How much will I owe if I return a book one week late?"

def retrieve(question,k):
    question_vector = embed(question)

    scored = []
    for item in index:
        score = similarity(question_vector, item["vector"])
        scored.append((score,item["text"]))

    scored.sort(reverse=True)
    return scored[0:k]


retrieved_list = retrieve(question,3)
list = []
for item in retrieved_list:
    list.append(item[1])


prompt = f"""Instructions: answer using only the text below. If the answer isn't there, say you don't know.
context:{list} 
question: {question}"""
history = [{"role" : "user", "parts" : [{"text" : prompt}]}]
print(ask_question(history))

