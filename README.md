# llm-inference-lab

Experiments in running and measuring LLM inference on a local GPU, with a small self-hosted chat app.

```
Browser --> Streamlit (chat UI) --> vLLM (runs the model)
```

Needs an NVIDIA GPU. Tested on a 6 GB RTX 3050 with `Qwen/Qwen2.5-0.5B-Instruct`.

## Chat app

```bash
docker compose up -d --build
```

Then open http://localhost. The model API on port 8000 is reachable from the host only, as it has no password.

## Inference baselines

Open the folder in VS Code and run **Dev Containers: Reopen in Container**, then:

```bash
python3 src/llm_inference_lab/naive_hugginface_inference.py
python3 src/llm_inference_lab/naive_vllm_inference.py
```

Stop the chat app first (`docker compose stop vllm`, from a terminal outside the container) to free the GPU.

One run each, one short prompt, 8 input and 200 output tokens:

| Backend | Output tokens/s |
|---|---|
| Hugging Face Transformers | 14.0 |
| vLLM | 126.2 |

## Test

```bash
uv run --no-project --with-requirements ui/requirements.txt python tests/test_app.py
```

## Plans

See [ROADMAP.md](ROADMAP.md).

## Credit

The chat app is based on the architecture in [Vishakha Sadhwani's video](https://www.youtube.com/watch?v=cm2tZm8lGSg). The code here is written separately and splits the app into two containers.
