"""Archived source-feature identity recognized only at the checkpoint boundary."""
import hashlib
SOURCE_RECIPE_IDENTITY = hashlib.sha256(b"qwen38_v75_H_R4_pforward_pbackward_v1").hexdigest()

def load_addons(module, state_dict):
    """Load an archived or current two-bank state without changing tensor values."""
    return module.load_state_dict(state_dict, strict=True)
