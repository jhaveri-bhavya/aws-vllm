# aws-vllm

A self-hosted LLM chat app: a Streamlit page talking to a [vLLM](https://docs.vllm.ai) server, run as two containers with Docker Compose.

```
Browser --> Streamlit (chat UI) --> vLLM (runs the model)
```

**Status:** runs locally on an NVIDIA RTX 3050 with a real model. The AWS deployment is still to do.

## Run

Needs an NVIDIA GPU.

```bash
docker compose up -d --build
```

Then open http://localhost. The model API on port 8000 is reachable from the host only, as it has no password.

## Test

```bash
uv run --no-project --with-requirements ui/requirements.txt python tests/test_app.py
```

## Credit

Based on the architecture in [Vishakha Sadhwani's video](https://www.youtube.com/watch?v=cm2tZm8lGSg). The code here is written separately and splits the app into two containers.
