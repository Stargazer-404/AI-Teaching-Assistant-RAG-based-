import requests
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

# print(r.json())

    # print("Status:", r.status_code)
    # print("Response:", r.text[:1000])

    # r.raise_for_status()
    embedding = r.json()["embeddings"]
    # print(embedding[0:5])
    return embedding

jsons = os.listdir("jsons")
print(jsons)
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
        print(f"Creating Embeddings for {json_file}")
    embeddings = create_embedding([c["text"] for c in content["chunks"]])

    for i, chunk in enumerate(content["chunks"]):
        # print(chunk)
        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)
        # if(i==3):#read 5 chunks for now
        #     break
    #     print(chunk)
    # break
# print(my_dicts)

df = pd.DataFrame.from_records(my_dicts)
# print(df)
#save this df
joblib.dump(df,"embeddings.joblib")
