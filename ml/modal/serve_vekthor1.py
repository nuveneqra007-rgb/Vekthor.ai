"""
Servidor serverless en GPU NVIDIA T4 para Vekthor-1 (alexanderlopez768/vekthor-1-3b) en Modal.com.

Despliegue en 3 comandos:
  1. pip install modal
  2. modal setup
  3. modal secret create vekthor1-secret VEKTHOR_API_KEY="tu_clave_secreta_larga"
  4. modal deploy ml/modal/serve_vekthor1.py

Coste en reposo: $0 (escala a 0 tras 3 minutos sin tráfico; Modal incluye $30/mes gratis).
"""

import os
import subprocess
import modal

MODEL_ID = "alexanderlopez768/vekthor-1-3b"
SERVED_MODEL_NAME = "vekthor-1"
PORT = 8000
MINUTES = 60

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.6.4",
        "huggingface_hub[hf_transfer]",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App("vekthor-1-api")
hf_cache_vol = modal.Volume.from_name("vekthor1-hf-cache", create_if_missing=True)


@app.function(
    image=vllm_image,
    gpu="T4",
    scaledown_window=3 * MINUTES,
    timeout=15 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("vekthor1-secret")],
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=PORT, startup_timeout=10 * MINUTES)
def serve():
    api_key = (os.environ.get("VEKTHOR_API_KEY") or "").strip()
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--dtype",
        "half",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--enforce-eager",
    ]
    if api_key:
        cmd.extend(["--api-key", api_key])

    print("Iniciando servidor vLLM de Vekthor-1:", MODEL_ID)
    subprocess.Popen(cmd)
