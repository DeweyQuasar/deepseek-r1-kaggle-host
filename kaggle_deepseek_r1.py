"""Bounded Kaggle host for DeepSeek-R1-Distill-Qwen-14B-abliterated.

Run this file as the only code cell in a Kaggle notebook configured with
Internet and two T4 GPUs.  Attach OPENCLAW_LLM_API_KEY and, to expose the
OpenAI-compatible endpoint, NGROK_AUTHTOKEN.  NGROK_DOMAIN is optional.
"""

import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timedelta, timezone

import requests


MODEL_ID = "deepseek-r1-distill-qwen-14b-abliterated"
MODEL_REPO = "mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-GGUF"
MODEL_REV = "1d54c9182e07ecd99ecf86bbf94b9037d67f42f0"
MODEL_FILE = "DeepSeek-R1-Distill-Qwen-14B-abliterated.Q4_K_M.gguf"
MODEL_SHA = "cfe01f42573013081f402f4b129a3149e7518c2f7d942149bb1b4ea192b292b0"
LLAMA_RELEASE = "b11588"
ASSETS = {
    "llama-b11588-bin-ubuntu-cuda-12.8-x64.tar.gz": "934be0343968d20f9bf9ea1ecfd3ad3ae0a243cbebc9539708c983ba1fec98d9",
    "cudart-llama-b11588-bin-ubuntu-cuda-12.8-x64.tar.gz": "0e2c637444198238328a1ab970defef0709eba1178b6685cc477ea128a2273f0",
}
ROOT = Path("/tmp/deepseek-r1-kaggle")
OUT = Path("/kaggle/working")
CONTEXT = 32768
MAX_SERVING_HOURS = 8


def server_command(binary, model, key_path):
    return [
        str(binary), "--model", str(model), "--alias", MODEL_ID,
        "--host", "127.0.0.1", "--port", "8080", "--api-key-file", str(key_path),
        "--ctx-size", str(CONTEXT), "--parallel", "1", "--n-gpu-layers", "99",
        "--split-mode", "layer", "--tensor-split", "1,1", "--jinja", "--flash-attn", "on",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
    ]


def write_report(report):
    (OUT / "inference-report.json").write_text(json.dumps(report, indent=2) + "\n")


def download(url, destination, expected_sha256):
    if destination.is_file():
        with destination.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() == expected_sha256:
                return
    partial = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with partial.open("wb") as target:
            for chunk in response.iter_content(8 * 1024 * 1024):
                target.write(chunk)
                digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {destination.name}")
    partial.replace(destination)


def get_secrets():
    """Return API key, optional tunnel token, and optional reserved domain."""
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        api_key = client.get_secret("OPENCLAW_LLM_API_KEY")
        if len(api_key) < 32 or any(char.isspace() for char in api_key):
            raise RuntimeError("OPENCLAW_LLM_API_KEY must be at least 32 non-whitespace characters")
        try:
            tunnel_token = client.get_secret("NGROK_AUTHTOKEN")
        except Exception:
            return api_key, None, None
        try:
            domain = client.get_secret("NGROK_DOMAIN").strip() or None
        except Exception:
            domain = None
        return api_key, tunnel_token, domain
    except RuntimeError:
        raise
    except Exception:
        return secrets.token_urlsafe(48), None, None


def wait_until_ready(server, headers, log_path):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("llama-server exited: " + log_path.read_text(errors="replace")[-6000:])
        try:
            response = requests.get("http://127.0.0.1:8080/health", headers=headers, timeout=5)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError("Model readiness timeout")


def smoke_check(headers):
    response = requests.post(
        "http://127.0.0.1:8080/v1/chat/completions",
        headers=headers,
        json={"model": MODEL_ID, "messages": [{"role": "user", "content": "Reply only with OK."}],
              "temperature": 0, "max_tokens": 16},
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    (OUT / "smoke-response.json").write_text(json.dumps(payload, indent=2) + "\n")
    unauthenticated = requests.post(
        "http://127.0.0.1:8080/v1/chat/completions",
        json={"model": MODEL_ID, "messages": [{"role": "user", "content": "OK"}]}, timeout=10,
    )
    if unauthenticated.status_code not in (401, 403):
        raise RuntimeError("Unauthenticated completion was not rejected")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"model": MODEL_ID, "model_repository": MODEL_REPO, "model_revision": MODEL_REV,
              "model_file": MODEL_FILE, "context": CONTEXT, "checks": {}, "endpoint": None}
    server = None
    tunnel = None
    key_path = ROOT / "api-key"
    api_key = tunnel_token = None
    try:
        gpu_text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True)
        report["gpu"] = gpu_text.strip().splitlines()
        if len(report["gpu"]) < 2:
            raise RuntimeError("This configuration requires GPU T4 x2; no silent CPU downgrade")
        api_key, tunnel_token, domain = get_secrets()
        for asset, asset_sha in ASSETS.items():
            archive = ROOT / asset
            download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{asset}", archive, asset_sha)
            with tarfile.open(archive) as tar:
                tar.extractall(ROOT / "bin", filter="data")
        model_path = ROOT / MODEL_FILE
        download(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{MODEL_FILE}", model_path, MODEL_SHA)
        binary = next((ROOT / "bin").rglob("llama-server"), None)
        if binary is None:
            raise RuntimeError("llama-server was missing from the verified release archive")
        binary.chmod(0o755)
        key_path.write_text(api_key + "\n")
        key_path.chmod(0o600)
        headers = {"Authorization": "Bearer " + api_key}
        environment = os.environ.copy()
        library_dirs = {str(path.parent) for path in (ROOT / "bin").rglob("*.so*")}
        environment["LD_LIBRARY_PATH"] = ":".join(sorted(library_dirs)) + ":" + environment.get("LD_LIBRARY_PATH", "")
        log_path = ROOT / "server.log"
        with log_path.open("w") as log:
            server = subprocess.Popen(server_command(binary, model_path, key_path), env=environment,
                                      stdout=log, stderr=subprocess.STDOUT)
        wait_until_ready(server, headers, log_path)
        report["checks"]["readiness"] = "authenticated health endpoint returned 200"
        smoke_check(headers)
        report["checks"]["completion"] = "authenticated completion returned JSON"
        report["checks"]["authentication"] = "unauthenticated completion was rejected"
        if not tunnel_token:
            report["status"] = "acceptance_passed_secret_required"
            write_report(report)
            return
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "ngrok==1.7.0"], check=True, timeout=180)
        import ngrok
        forward_args = {"authtoken": tunnel_token}
        if domain:
            forward_args["domain"] = domain
        tunnel = ngrok.forward("http://127.0.0.1:8080", **forward_args)
        report["endpoint"] = tunnel.url().rstrip("/") + "/v1"
        report["status"] = "serving"
        report["serving_started_utc"] = datetime.now(timezone.utc).isoformat()
        report["serving_expires_utc"] = (datetime.now(timezone.utc) + timedelta(hours=MAX_SERVING_HOURS)).isoformat()
        write_report(report)
        print("OPENCLAW_BASE_URL=" + report["endpoint"], flush=True)
        deadline = time.monotonic() + MAX_SERVING_HOURS * 3600
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("Serving process stopped")
            time.sleep(5)
        report["status"] = "session_expired"
        write_report(report)
    except Exception as exc:
        report["status"] = "failed"
        message = str(exc)
        for secret in (api_key, tunnel_token):
            if secret:
                message = message.replace(secret, "[REDACTED]")
        report["error"] = message
        write_report(report)
        raise
    finally:
        if tunnel is not None:
            ngrok.disconnect(tunnel.url())
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        key_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
