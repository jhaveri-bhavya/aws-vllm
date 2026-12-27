# aws-vllm

A self-hosted LLM chat app: a Streamlit page talking to a [vLLM](https://docs.vllm.ai) server, run as two containers with Docker Compose.

```
Browser --> Streamlit (chat UI) --> vLLM (runs the model)
```

**Status:** work in progress. The chat page is tested against a fake model server. A full run with a real model and the AWS deployment are still to do.

## Run

```bash
docker compose up -d --build                                              # CPU (needs AVX2, AVX-512 recommended)
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build          # NVIDIA GPU
```

Then open http://localhost. The model API on port 8000 is reachable from the host only, as it has no password.

## Test

```bash
uv run --no-project --with-requirements ui/requirements.txt python tests/test_app.py
```

## Credit

Based on the architecture in [Vishakha Sadhwani's video](https://www.youtube.com/watch?v=cm2tZm8lGSg). The code here is written separately and splits the app into two containers.
