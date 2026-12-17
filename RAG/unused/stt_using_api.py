
# # Install the assemblyai package by executing the command "pip install assemblyai"

import assemblyai as aai
# from deep_translator import GoogleTranslator


aai.settings.api_key = "129d740a1b4c4ce4ae891b51fd4b22eb"

audio_file = "audios/1.mp3"

config = aai.TranscriptionConfig(
    speech_models=["universal-3-5-pro", "universal-2"],
    language_detection=True,
    speaker_labels=True,
)

transcript = aai.Transcriber().transcribe(audio_file, config=config)

if transcript.status == aai.TranscriptStatus.error:
    raise RuntimeError(f"Transcription failed: {transcript.error}")

# print(transcript.text)

# for utterance in transcript.utterances:
#     print(f"Speaker {utterance.speaker}: {utterance.text}")

original = transcript.text

# Translate Hindi → English
translated_text = GoogleTranslator(source="auto", target="en").translate(original)

# print("=== Original ===")
# print(original_text)

print("\n=== English Translation ===")
print(translated_text)

# -----------------------------------------------
# -----------------------------------------------

# using google genai 
# Install the google-enai package by executing the command "pip install google-genai"

# from google import genai
# from deep_translator import GoogleTranslator

# api_key = "AQ.Ab8RN6KmYfFuzkUWuBiQK4cTv-9kbZ8qqNbm9nEEXKGuUULgRA"

# client = genai.Client(
#     api_key=api_key,
#     http_options={"api_version": "v1beta"}
#     )


# audio_file = client.files.upload(file=r"C:\Users\reshm\Desktop\rag-ppractise\audios\6 _SEO and Core Web Vitals in HTML.mp3")

# response = client.interactions.create(
#     model="gemini-3.5-transcribe",
#     input=[
#         {
#             "type": "audio",
#             "uri": audio_file.uri,
#             "mime_type": audio_file.mime_type,
#         }
#     ],
# )
# # print(response)

# hindi_text = response.output_text

# english_text = GoogleTranslator(
#     source = "hi",
#     target = "en"
# ).translate(hindi_text)

# print("English Transcription")
# print(english_text)