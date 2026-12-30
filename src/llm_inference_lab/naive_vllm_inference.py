#!/usr/bin/env python3

# baseline
import time
from vllm import LLM, SamplingParams

def main():
    llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", dtype="half", max_model_len=2048, gpu_memory_utilization=0.75)
    start = time.perf_counter()
    out = llm.generate(["What is special about python programming language?"], 
                       SamplingParams(max_tokens=200)
                       )
    seconds = time.perf_counter() - start
    print(out[0].outputs[0].text)

    output_tokens = len(out[0].outputs[0].token_ids)
    print(f"input tokens: {len(out[0].prompt_token_ids)}, output tokens: {output_tokens}, "
          f"time: {seconds:.2f} s, speed: {output_tokens / seconds:.1f} output tokens/s")


if __name__ == "__main__":
    main()
