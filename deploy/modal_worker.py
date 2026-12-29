"""
Serverless GPU worker for SmashLog (BadmintonTracking) on Modal (NVIDIA L4).

Deploy once:
    modal deploy deploy/modal_worker.py

Then configure your web server with:
    AI_WORKER_MODE=remote
    AI_WORKER_URL=https://<your-modal-endpoint>.modal.run
    AI_WORKER_TOKEN=<matching token from Modal Secret "smashlog-worker-auth">
"""

import os
import pathlib
import subprocess

import modal

app = modal.App("smashlog-ai-worker")

weights_vol = modal.Volume.from_name("smashlog-weights", create_if_missing=True)

worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "curl", "libgl1", "libglib2.0-0", "ca-certificates")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get install -y nodejs")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir("ai_core", remote_path="/app/ai_core")
    .add_local_dir("backend", remote_path="/app/backend")
    .add_local_dir("schema", remote_path="/app/schema")
    .add_local_dir("config", remote_path="/app/config")
    .add_local_dir("scripts", remote_path="/app/scripts")
    .add_local_file("frontend/server.mjs", remote_path="/app/frontend/server.mjs")
    .add_local_file("frontend/aiWorkerClient.mjs", remote_path="/app/frontend/aiWorkerClient.mjs")
    .add_local_file("frontend/proxy_utils.mjs", remote_path="/app/frontend/proxy_utils.mjs")
    .add_local_file("frontend/workflow.mjs", remote_path="/app/frontend/workflow.mjs")
)


@app.function(
    image=worker_image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=1800,
    scaledown_window=300,
    volumes={"/app/weights": weights_vol},
    secrets=[modal.Secret.from_name("smashlog-worker-auth")],
)
@modal.web_server(3000, startup_timeout=120)
def worker_web():
    weights_dir = pathlib.Path("/app/weights")
    if not (weights_dir / "yolo11n-pose.pt").exists() or not (weights_dir / "tracknetv3.pt").exists():
        subprocess.run(["python", "-m", "scripts.download_weights"], cwd="/app", check=True)
        weights_vol.commit()

    env = {
        **os.environ,
        "PORT": "3000",
        "AI_WORKER_ROLE": "worker",
        "AI_WORKER_MODE": "local",
        "PYTHON_BIN": "python",
    }
    subprocess.Popen(["node", "/app/frontend/server.mjs"], cwd="/app/frontend", env=env)
