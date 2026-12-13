"""Load a retriever for the demo/test scripts: `--retriever toy` or `--retriever path/to/file.py:ClassName`
or `--retriever some.module:ClassName`. The class is created with no arguments, and if it has an
`attach(backend)` method that is called (to subscribe to backend.on_message_added / on_message_evicted)."""
import importlib
import importlib.util
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def load_retriever(spec, backend):
    if spec in (None, "", "toy"):
        from streaming_backend.toy_retriever import KeywordRetriever

        obj = KeywordRetriever()
    else:
        mod_name, _, attr = spec.partition(":")
        if mod_name.endswith(".py"):
            sp = importlib.util.spec_from_file_location("user_retriever", mod_name)
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
        else:
            mod = importlib.import_module(mod_name)
        obj = getattr(mod, attr or "Retriever")()
    if hasattr(obj, "attach"):
        obj.attach(backend)
    return obj
