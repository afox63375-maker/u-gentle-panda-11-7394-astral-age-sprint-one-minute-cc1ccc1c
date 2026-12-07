"""Entrypoint for the Astral Age pilot entry.

Hands in the sheet of stills (keyframes.jpg) that the entry's own video
program produced, by copying it to the output directory the grader reads.
Standard library only.
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "keyframes.jpg")

out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
os.makedirs(out_dir, exist_ok=True)
if not os.path.isfile(SOURCE):
    raise FileNotFoundError(f"keyframes sheet not found: {SOURCE}")
out = os.path.join(out_dir, "entry.png")
shutil.copyfile(SOURCE, out)
print(out)
