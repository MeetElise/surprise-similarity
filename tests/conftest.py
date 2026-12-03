"""Shared fixtures. Tests run fully offline: a tiny random-weight SentenceTransformer is built on the fly."""
import pytest
import torch

WORDS = (
    "the a my dog pet potato furry puppy alsatian jude cat car house lease rent apartment tour maintenance "
    "leak sink doctor patient appointment bill this matter is none science sports music health food travel"
).split()


def build_tiny_sentence_transformer(path):
    from tokenizers import Tokenizer, models as tok_models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from sentence_transformers import SentenceTransformer, models

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = specials + sorted(set(WORDS)) + list("abcdefghijklmnopqrstuvwxyz") + [f"##{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
    vocab = {w: i for i, w in enumerate(vocab)}
    tok = Tokenizer(tok_models.WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    hf_tok = BertTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )
    torch.manual_seed(0)
    cfg = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        max_position_embeddings=64, initializer_range=0.5, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    hf_dir = str(path) + "_hf"
    BertModel(cfg).save_pretrained(hf_dir)
    hf_tok.save_pretrained(hf_dir)
    word = models.Transformer(hf_dir, max_seq_length=32)
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
    SentenceTransformer(modules=[word, pool, models.Normalize()]).save(str(path))
    return str(path)


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory):
    return build_tiny_sentence_transformer(tmp_path_factory.mktemp("models") / "tiny-st")
