# Stamp the clock BEFORE the heavy import chain below (llm -> flash_attn ->
# torch ...): a spawned child importing any submodule executes THIS file
# first, so "child boot so far" is measured from here. server.py reads this
# stamp for [child] imports — placing the stamp there instead measured only
# the microseconds after the package chain had already run (field jobs
# printed [child] imports: 0.00s while the chain itself costs ~3s).
import time

_CHILD_T0 = time.perf_counter()

from nanovllm_voxcpm.llm import VoxCPM

try:
    from nanovllm_voxcpm._version import version as __version__
except Exception:
    try:
        import importlib.metadata

        __version__ = importlib.metadata.version("nano-vllm-voxcpm")
    except Exception:
        __version__ = "0.0.0"

__all__ = [
    "VoxCPM",
    "__version__",
]
