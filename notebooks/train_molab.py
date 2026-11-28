# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo"]
# ///
import marimo

app = marimo.App()

@app.cell
def _():
    import marimo as mo
    start = mo.ui.run_button(label="Run BotPsy LoRA pilot")
    start
    return mo, start

@app.cell
def _(mo, start):
    mo.stop(not start.value)
    import subprocess
    import sys
    from pathlib import Path
    from datetime import datetime, timezone
    from urllib.request import urlretrieve
    root = Path("hermit-post-training-bot")
    root.mkdir(exist_ok=True)
    trainer = root / "train_pivot.py"
    urlretrieve("https://raw.githubusercontent.com/Abraham2106/hermit-post-training/277214a067f4fd117208bec5c06b8b521f96efed/train_pivot.py", trainer)
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, "transformers==5.9.0", "peft", "accelerate", "datasets"], check=True)
    run = root / datetime.now(timezone.utc).strftime("pivot-%Y%m%d-%H%M%S")
    subprocess.run([sys.executable, str(trainer), "--output", str(run), "--steps", "100"], check=True)
    mo.md(f"Artifacts: `{run}`")
    return

if __name__ == "__main__":
    app.run()
