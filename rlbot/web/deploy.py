"""Build the static site and push it to a free Hugging Face static Space.

    hf auth login                                   # once; a token with write access
    python -m rlbot.web.deploy USER/generals-rl     # creates the Space if needed and uploads the site

Everything runs in the visitor's browser (rlbot/web/static/engine.js), so the Space needs no server
and stays free. Built by `rlbot.web.export` into a temp folder; the repo is not touched.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from rlbot.web.export import build

CARD = """\
---
title: generals.io RL agent
emoji: ⚔️
colorFrom: red
colorTo: blue
sdk: static
pinned: false
---

Play our PPO agent for generals.io in the browser, watch training replays, and read the report.
Source: https://github.com/nmarmi/GeneralsIO-RLBot
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("space", help="Hugging Face Space id, e.g. USER/generals-rl")
    a = p.parse_args()
    out = build(Path(tempfile.mkdtemp(prefix="generals_site_")) / "site")
    (out / "README.md").write_text(CARD)
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.space, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(repo_id=a.space, repo_type="space", folder_path=out, delete_patterns="*",
                      commit_message="deploy website")
    print(f"live at {api.space_info(a.space).host}  (Space page: https://huggingface.co/spaces/{a.space})")


if __name__ == "__main__":
    main()
