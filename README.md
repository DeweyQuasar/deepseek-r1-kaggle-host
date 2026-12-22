# DeepSeek R1 14B Kaggle host

This repository contains one Kaggle-ready Python cell for hosting
`DeepSeek-R1-Distill-Qwen-14B-abliterated` through llama.cpp's
OpenAI-compatible API.

## Kaggle setup

1. Create a private Kaggle notebook linked to `kaggle_deepseek_r1.py`.
2. Enable Internet and select **GPU T4 x2**. The program refuses to run with
   fewer than two GPUs and does not fall back to CPU.
3. Add the Kaggle secrets below; secret values are never committed or printed.

   - `OPENCLAW_LLM_API_KEY` — at least 32 non-whitespace characters.
   - `NGROK_AUTHTOKEN` — optional; without it, the notebook runs finite local
     acceptance checks and exits without exposing an endpoint.
   - `NGROK_DOMAIN` — optional reserved ngrok domain. Omit it to use the
     tunnel URL assigned by ngrok.

4. Save a version and run it. After the authenticated local smoke checks pass,
   the notebook logs `OPENCLAW_BASE_URL=.../v1` and writes
   `inference-report.json` to Kaggle output.

## Pinning and runtime

The host pins the Q4_K_M GGUF to a Hugging Face commit and SHA-256 checksum:

- Repository: `mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-GGUF`
- Revision: `1d54c9182e07ecd99ecf86bbf94b9037d67f42f0`
- File: `DeepSeek-R1-Distill-Qwen-14B-abliterated.Q4_K_M.gguf`
- Context: 32,768 tokens, one request in parallel, model layers split evenly
  across both T4 GPUs.

The serving window is bounded to eight hours. The process then disconnects its
tunnel, stops the server, and removes the temporary API-key file.

## Verification boundary

`RUNNING` only means Kaggle allocated a worker. Treat the endpoint as ready
only after an authenticated `/models`, completion, and streaming probe from the
intended client route succeed.
