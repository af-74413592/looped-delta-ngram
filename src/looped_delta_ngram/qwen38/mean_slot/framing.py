from .backend import SourceFraming
SOURCE_PREFIX="<|im_start|>user\n"
def source_framing(tokenizer) -> SourceFraming:
    """Retokenize the frozen Mean-Slot prefix with the actual 3.8 tokenizer."""
    ids = tokenizer.encode(SOURCE_PREFIX, add_special_tokens=False)
    if not ids:
        raise ValueError('the fixed Mean-Slot source template must have native token IDs')
    return SourceFraming(tuple(ids), (), 0, False)
