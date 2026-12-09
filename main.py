#!/usr/bin/env python3
"""Astral Age Sprint entrypoint (stdlib only).

The video was made before entry by generate.py on the author's machine.
This program just hands in the sheet of its stills, keyframes.jpg, as
/output/entry.png, and prints that path.
"""
import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "keyframes.jpg"), out)
print(out)
