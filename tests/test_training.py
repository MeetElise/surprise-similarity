import copy

import pytest
import torch

from surprise_similarity import SurpriseSimilarity


def _max_param_change(before, model):
    after = model.state_dict()
    return max(float((after[k].float() - before[k].float()).abs().max()) for k in before)


def _quiet_train(ss, capsys, **kwargs):
    ss.train(**kwargs)
    capsys.readouterr()


def test_finetuning_updates_weights_on_small_dataset(tiny_model_path, capsys):
    """Fewer pairs than the batch size (64) used to train with a learning rate of 0 on sentence-transformers>=3."""
    ss = SurpriseSimilarity(tiny_model_path)
    ss.string_encoder.set_model(tiny_model_path)
    before = copy.deepcopy(ss.string_encoder.model.state_dict())
    _quiet_train(ss, capsys, keys=["dog", "pet"], queries=["jude", "jude"], min_its=1, max_its=1)
    assert _max_param_change(before, ss.string_encoder.model) > 0


def test_finetuning_learns_toy_task(tiny_model_path, capsys):
    keys = ["dog", "pet", "puppy", "potato", "food", "bill"]
    queries = ["jude", "jude", "jude", "food", "food", "food"]
    ss = SurpriseSimilarity(tiny_model_path)
    _quiet_train(ss, capsys, keys=keys, queries=queries, lr_factor=500, max_its=20)
    preds = ss.predict(keys=keys, queries=["jude", "food"])
    assert sum(p == q for p, q in zip(preds, queries)) >= 5


def test_none_query_is_not_templated(tiny_model_path):
    ss = SurpriseSimilarity(tiny_model_path)
    seen = {}

    def spy(keys, queries, **kwargs):
        seen["queries"] = queries
        raise RuntimeError("stop")

    ss.string_encoder.train = spy
    with pytest.raises(RuntimeError):
        ss.train(keys=["dog", "pet", "potato"], queries=["jude", "jude", None])
    assert seen["queries"] == ["this matter is jude", "this matter is jude", None]


def test_labels_are_templated_like_queries(tiny_model_path):
    ss = SurpriseSimilarity(tiny_model_path)
    seen = {}

    def spy(keys, queries, **kwargs):
        seen["labels"] = kwargs["labels"]
        raise RuntimeError("stop")

    ss.string_encoder.train = spy
    with pytest.raises(RuntimeError):
        ss.train(keys=["dog", "potato"], queries=["jude", "food"], labels=["jude", "food"])
    assert seen["labels"] == ["this matter is jude", "this matter is food"]


def test_target_train_f1_none_still_trains(tiny_model_path, capsys):
    """The loss used to read 0 before any training, so loss-only stopping exited without training."""
    ss = SurpriseSimilarity(tiny_model_path)
    ss.string_encoder.set_model(tiny_model_path)
    before = copy.deepcopy(ss.string_encoder.model.state_dict())
    _quiet_train(ss, capsys, keys=["dog", "potato"], queries=["jude", "food"], target_train_f1=None,
                 min_its=0, max_its=2)
    assert _max_param_change(before, ss.string_encoder.model) > 0


def test_target_train_f1_none_with_progress_does_not_crash(tiny_model_path, capsys):
    ss = SurpriseSimilarity(tiny_model_path)
    _quiet_train(ss, capsys, keys=["dog", "potato"], queries=["jude", "food"], target_train_f1=None,
                 show_progress=True, max_its=1)


def test_loss_only_progress_is_not_reported_complete_early(tiny_model_path, capsys, monkeypatch):
    """With target_train_f1=None, progress must follow the loss target instead of jumping to 100%."""
    import surprise_similarity.string_encoder as string_encoder

    reported = []
    monkeypatch.setattr(string_encoder, "print_progress", lambda percent, *a, **k: reported.append(percent))
    ss = SurpriseSimilarity(tiny_model_path)
    _quiet_train(ss, capsys, keys=["dog", "potato"], queries=["jude", "food"], target_train_f1=None,
                 target_train_loss=1e-6, show_progress=True, max_its=2)
    assert reported and max(reported) < 100


def test_cosine_similarity_loss_is_supported(tiny_model_path, capsys):
    ss = SurpriseSimilarity(tiny_model_path)
    _quiet_train(ss, capsys, keys=["dog", "potato"], queries=["jude", "food"], loss="CosS", max_its=1)


def test_max_its_is_respected(tiny_model_path, capsys):
    ss = SurpriseSimilarity(tiny_model_path)
    ss.string_encoder.set_model(tiny_model_path)
    calls = []
    original = ss.string_encoder._fit
    ss.string_encoder._fit = lambda *a, **k: calls.append(1) or original(*a, **k)
    _quiet_train(ss, capsys, keys=["dog", "potato"], queries=["jude", "food"], target_train_f1=1.01, max_its=3)
    assert len(calls) == 3


def test_unknown_loss_raises(tiny_model_path):
    ss = SurpriseSimilarity(tiny_model_path)
    with pytest.raises(ValueError):
        ss.train(keys=["dog"], queries=["jude"], loss="nope")


def test_half_precision_model_trains_without_nan(tiny_model_path, capsys):
    """transformers>=5 loads fp16 checkpoints (e.g. sentence-t5-base) in fp16; AdamW then turned weights into NaN."""
    ss = SurpriseSimilarity(tiny_model_path)
    ss.string_encoder.set_model(tiny_model_path)
    ss.string_encoder.model.half()
    before = {k: v.float().clone() for k, v in ss.string_encoder.model.state_dict().items()}
    with pytest.warns(UserWarning, match="float32"):
        _quiet_train(ss, capsys, keys=["dog", "pet"], queries=["jude", "jude"], min_its=2, max_its=2)
    after = ss.string_encoder.model.state_dict()
    assert not any(torch.isnan(v.float()).any() for v in after.values())
    assert _max_param_change(before, ss.string_encoder.model) > 0
    assert not torch.isnan(ss.encode_string(["dog"])).any()
