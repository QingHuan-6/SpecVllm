import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


# 建议从这里读。往下跟 llm.generate()，进入 engine/llm_engine.py。
def main():
    # 模型目录里需要已有 Qwen3 的配置、分词器和权重文件。
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    # 单卡运行。enforce_eager=True 表示逐步执行，不使用 CUDA Graph 重放。
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    # 聊天模板加上模型需要的用户角色标记和助手回答起始标记。
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    # 引擎内部会把 prompt 转成 token ID，返回每条请求的文本和 token ID。
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


# 直接执行脚本才启动引擎，避免启动工作进程时重复运行 main()。
if __name__ == "__main__":
    main()
