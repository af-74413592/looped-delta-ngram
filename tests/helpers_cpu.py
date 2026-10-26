"""Original tiny frozen-Qwen fixtures with package imports, shared by CPU tests."""
import re
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM
from looped_delta_ngram.memory import LoopedMemory, MemoryConfig
from looped_delta_ngram.model.pilot import Pilot


class ToyTokenizer:
    eos_token_id = 1

    def __init__(self):
        self.vocabulary = {}

    def pieces(self, text):
        return list(re.finditer(r"\w+|[^\w\s]", text))

    def encode(self, text, add_special_tokens=False):
        result = []
        for piece in self.pieces(text):
            self.vocabulary.setdefault(piece[0], len(self.vocabulary) + 2)
            result.append(self.vocabulary[piece[0]])
        return result

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text),
                "offset_mapping": [(piece.start(), piece.end()) for piece in self.pieces(text)]}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        assert len(messages) == 1 and messages[0]["role"] == "user"
        assert enable_thinking is False and add_generation_prompt is True
        text = "<user> " + messages[0]["content"] + "\n</user>\n<assistant>"
        return self.encode(text) if tokenize else text

    def decode(self, ids, skip_special_tokens=True):
        inverse = {value: key for key, value in self.vocabulary.items()}
        return " ".join(inverse.get(token, "?") for token in ids if token != self.eos_token_id)

def tiny_pilot(mode="recompose", score_mode="scaled_dot", temperature=1.0,
               gate_policy="always_on", diagnostics=False, retrieval_space="registered"):
    torch.manual_seed(13)
    pilot = Pilot.__new__(Pilot)
    nn.Module.__init__(pilot)
    pilot.tokenizer = ToyTokenizer()
    config = Qwen3Config(
        vocab_size=256, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, attention_dropout=0.0, max_position_embeddings=512,
        eos_token_id=1, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    pilot.base = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    pilot.base.requires_grad_(False)
    pilot.mem = LoopedMemory(MemoryConfig(
        hidden_size=32, num_heads=2, row_dim=32, buckets=16,
        writer_width=12, key_dim=4, head_dim=3, delta_cap=10.0, seed=13,
        score_mode=score_mode, retrieval_space=retrieval_space,
    ))
    pilot.mem.memory_gate.requires_grad_(gate_policy == "learned")
    pilot.gate_policy = gate_policy
    pilot.gate_warmup = False
    pilot.gate_threshold = 0.5
    pilot.read_temperature = temperature
    pilot.diagnostics = diagnostics
    pilot.recall_projection = nn.Linear(32, 32, bias=False)
    nn.init.eye_(pilot.recall_projection.weight)
    pilot.embed_rms = float(pilot.base.get_input_embeddings().weight.float().square().mean().sqrt())
    pilot.input_mode = mode
    pilot.device = torch.device("cpu")
    pilot.eos = 1
    pilot.no_d2 = False
    pilot.no_d3 = False
    pilot.no_recall = False
    pilot.last_trace = []
    pilot.last_loss_breakdown = {}
    return pilot
