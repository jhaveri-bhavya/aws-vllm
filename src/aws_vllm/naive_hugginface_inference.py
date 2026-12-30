#!/usr/bin/env python3

# hugging face baseline
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda")
    inputs = tokenizer("What is special about python programming language?", return_tensors="pt").to("cuda")

    start = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=200)
    seconds = time.perf_counter() - start

    input_tokens = inputs.input_ids.shape[1]
    new_tokens = out[0, input_tokens:]  # generate() returns the prompt followed by the answer
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))
    print(f"input tokens: {input_tokens}, output tokens: {len(new_tokens)}, "
          f"time: {seconds:.2f} s, speed: {len(new_tokens) / seconds:.1f} output tokens/s")


if __name__ == "__main__":
    main()
