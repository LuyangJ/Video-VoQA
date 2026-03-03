from .base import ModelAdapter
from .llamafactory_adapter import LLaMAFactoryAdapter
from .tinyllava_adapter import TinyLLaVAAdapter


def get_adapter(name: str):
    if name == "tinyllava":
        return TinyLLaVAAdapter
    if name == "llamafactory":
        return LLaMAFactoryAdapter
    raise ValueError(f"Unknown adapter: {name}")
