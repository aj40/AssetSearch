# OpenAI Tests

[[CLIP]](https://openai.com/research/clip)
[[Whisper]](https://openai.com/research/whisper)

This is an exploration of various applications of OpenAI technology.

## Getting Started

Before trying to run anything, make sure to run:

    python3 venv .venv && source .venv/bin/activate && pip3 install -r requirements.txt

### Thornburg x OpenAI Visual Search

The Streamlit App `Home.py` uses CLIP to search through frames and renders clips using ffmpeg scene detection. It also allows for caption and image hybrid search both semantically and keyword based.

Frame embeddings, caption embeddings, and any metadata are stored in LanceDB tables.

To run `Home.py`, in a virtual environment, run:

    streamlit run Home.py
