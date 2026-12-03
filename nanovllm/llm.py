from nanovllm.engine.llm_engine import LLMEngine


# 对外的 LLM 入口，实际推理逻辑由父类 LLMEngine 提供。
class LLM(LLMEngine):
    pass
