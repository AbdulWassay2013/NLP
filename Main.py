import requests
from config import HF_API_KEY
API = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-mnli"

HEAD = {"Authorization": f"Bearer {HF_API_KEY}"}
TOPICS = ["sports", "politics", "technology", "health","business"]

def classify(text):
    r = requests.post(API,headers = HEAD,json = {
        "inputs": text,
        "parameters": {
            "candidate_labels": TOPICS
        }
        }
    )
    return r.json()

def show(text,preds):
    preds = sorted(preds,key = lambda x : x["score"],reverse = True)
    best = preds[0]
    print("\n"+" = "* 50)
    print("Headline ",text)
    print(f"Best : {best['label']}({best['score']*100:.2f}%)")
    print("Top 3")
    for p in preds[:3]:
        print(f"{p['label']:<10} : {p['score']*100:.2f}%")
    print(" = "* 50)
while True:
    text = input("Enter Headline or Exit : ")
    if text.lower() == "exit":
        break
    if text:
        try:
            show(text,classify(text))
        except Exception as e:
            print("Error ",e)
