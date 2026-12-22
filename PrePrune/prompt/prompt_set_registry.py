from typing import Type
try:
    from class_registry import ClassRegistry
except ImportError:
    class ClassRegistry:
        """Minimal fallback for environments without class-registry installed."""

        def __init__(self):
            self._classes = {}

        def register(self, name):
            def decorator(cls):
                self._classes[name] = cls
                return cls

            return decorator

        def get(self, name, *args, **kwargs):
            return self._classes[name](*args, **kwargs)

        def get_class(self, name):
            return self._classes[name]

        def keys(self):
            return self._classes.keys()

from PrePrune.prompt.prompt_set import PromptSet

class PromptSetRegistry:
    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        return cls.registry.register(*args, **kwargs)
    
    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs) -> PromptSet:
        return cls.registry.get(name, *args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        return cls.registry.get_class(name)
