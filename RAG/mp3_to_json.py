
#for nvidea gpu 

# import whisper
# import json
# import os

# model = whisper.load_model("large-v2")

# audios = os.listdir("audios")

# for audio in audios:
#     if("_" in audio):
#         number = audio.split(" _")[0]
#         title = audio.split(" _")[1][:-4]
#         print(number, title)
#         result = model.transcribe(audio= f"audios/{audio}",
#                                 language = "hi", 
#                                 task = "translate",
#                                 word_timestamps=False)

#         chunks = []
#         for segment in result["segments"]:
#             chunks.append({"number":number,"title":title,"start": segment["start"], "end": segment["end"], "text": segment["text"]})

#         chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

#         with open(f"jsons/{audio}.json", "w") as f:
#             json.dump(chunks_with_metadata,f)


# for intel dgpu
import sys
print("Python executable:", sys.executable)

import whisper
print("Whisper location:", getattr(whisper, "__file__", "Unknown"))
print("Has load_model:", hasattr(whisper, "load_model"))

import whisper
import torch #for intel dgpu
import json
import os

# Select Intel GPU
device = "xpu" if torch.xpu.is_available() else "cpu"

print(f"Using device: {device}")

# Load Whisper large-v2
model = whisper.load_model("medium.en", device=device)

audios = os.listdir("audios")

for audio in audios:
    if "_" in audio:
        number = audio.split(" _")[0]
        title = audio.split(" _")[1][:-4]

        print(number, title)

        result = model.transcribe(
            audio=f"audios/{audio}",
            language="hi",
            task="translate",
            word_timestamps=False
        )

        chunks = []

        for segment in result["segments"]:
            chunks.append({
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })

        chunks_with_metadata = {
            "chunks": chunks,
            "text": result["text"]
        }

        os.makedirs("jsons", exist_ok=True)

        with open(f"jsons/{audio}.json", "w", encoding="utf-8") as f:
            json.dump(
                chunks_with_metadata,
                f,
                ensure_ascii=False,
                indent=2
            )

print("Transcription completed!")




