"""Memory as LLM tools and two small agent loops, for the Anthropic Messages API and OpenAI-compatible APIs.
No network code and no provider SDK here: the loops take your own `send(messages, tools)`.

    from bitskitten.llm import MemoryTools, run_anthropic, run_openai
    mt = MemoryTools(index)                     # any object with search / get (/ add for memory_remember)
    run_anthropic(send, messages, mt)           # loop until the model stops calling tools

Usage statistics from the log: `python -m bitskitten.llm.report usage.jsonl`.
"""
from .tools import MemoryTools, FactTools, run_anthropic, run_openai, usage_of, text_id

__all__ = ["MemoryTools", "FactTools", "run_anthropic", "run_openai", "usage_of", "text_id"]
