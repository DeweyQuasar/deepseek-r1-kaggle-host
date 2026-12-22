import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "kaggle_deepseek_r1.py"


def load_module():
    spec = importlib.util.spec_from_file_location("kaggle_deepseek_r1", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pins_the_requested_deepseek_gguf_artifact():
    module = load_module()

    assert module.MODEL_ID == "deepseek-r1-distill-qwen-14b-abliterated"
    assert module.MODEL_REPO == "mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-GGUF"
    assert module.MODEL_REV == "1d54c9182e07ecd99ecf86bbf94b9037d67f42f0"
    assert module.MODEL_FILE == "DeepSeek-R1-Distill-Qwen-14B-abliterated.Q4_K_M.gguf"
    assert module.MODEL_SHA == "cfe01f42573013081f402f4b129a3149e7518c2f7d942149bb1b4ea192b292b0"


def test_server_configuration_uses_two_t4s_and_the_model_chat_template():
    module = load_module()

    command = module.server_command(Path("/tmp/llama-server"), Path("/tmp/model.gguf"), Path("/tmp/key"))

    assert command[command.index("--alias") + 1] == module.MODEL_ID
    assert command[command.index("--ctx-size") + 1] == "32768"
    assert command[command.index("--tensor-split") + 1] == "1,1"
    assert "--jinja" in command
    assert "--flash-attn" in command


def test_tunnel_cleanup_uses_the_ngrok_module_api():
    source = MODULE_PATH.read_text()

    assert "ngrok.disconnect(tunnel.url())" in source
