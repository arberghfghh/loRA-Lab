"""Kōbō's own server and drawing engine, so the app runs without ComfyUI. Started by kobo_app.py.

paths.py     the folders for models, pictures and saved data
server.py    the web server: queue, progress messages, pictures, model lists
graph.py     runs the steps the page sends for one picture
nodes.py     what each step does
sd.py        SD 1.5 and SDXL checkpoints, LoRAs and VAEs (Hugging Face diffusers)
text.py      turns a prompt into what the text encoders read: weights, long prompts
sampling.py  samplers and schedulers
"""
