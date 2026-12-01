"""Build a tiny random Llama (GQA) + tokenizer for CPU development without HF hub access.

    python tools/make_tiny_model.py /tmp/tiny-llama
"""
import sys, torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
out = sys.argv[1]
text = ["Large language models generate text in two distinct phases prefill and decode."] * 50
tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=500, special_tokens=["<unk>","<s>","</s>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
hf = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>")
hf.save_pretrained(out)
torch.manual_seed(0)
cfg = LlamaConfig(vocab_size=hf.vocab_size, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                  bos_token_id=1, eos_token_id=2)
m = LlamaForCausalLM(cfg)
m.save_pretrained(out)
print("ok", hf.vocab_size)
