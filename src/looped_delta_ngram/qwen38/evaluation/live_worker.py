"""vLLM dynamically appends this extension to each GPU worker's base classes."""
from ..mean_slot.vllm_worker import MeanSlotVLLMWorkerExtension
from .live_probe import LiveProbeMixin
from .live_state import LiveStateMixin
from .live_write import LiveWriteMixin


class EvaluationWorker(LiveStateMixin, LiveProbeMixin, LiveWriteMixin, MeanSlotVLLMWorkerExtension):
    """Add writable trajectory checkpoints and teacher forcing to the live reader."""
