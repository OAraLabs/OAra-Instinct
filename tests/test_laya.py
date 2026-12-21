"""The Laya adapter, on a tiny random ModernBERT (no download needed)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import ModernBertConfig, ModernBertModel  # noqa: E402

from instinct.embed.pins import model_dir  # noqa: E402
from instinct.laya.backend import NONE_KEY, LayaBackend, render_state  # noqa: E402
from instinct.laya.model import DecisionModel, Question, build_sequence  # noqa: E402
from instinct.laya.pins import LAYA_TYPED_DECISIONS  # noqa: E402
from instinct.laya.train import Example, TrainConfig, fine_tune  # noqa: E402
from instinct.types import (  # noqa: E402
    ABSTAIN,
    CallFact,
    DecisionPoint,
    DecisionRequest,
    ModelId,
    Option,
)

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
WORDS = [
    "choice",
    "question",
    "which",
    "tool",
    "should",
    "the",
    "agent",
    "call",
    "next",
    "none",
    "if",
    "it",
    "answer",
    "user",
    "now",
    "without",
    "calling",
    "a",
    "bash",
    "run",
    "shell",
    "command",
    "read_file",
    "read",
    "file",
    "web_search",
    "search",
    "web",
    "no",
    "round",
    "earlier_calls",
    "request",
    "ok",
    "err",
    "exit",
    "short",
    "result",
    "please",
    "check",
    "logs",
    "thanks",
    "bye",
]
VOCAB = [
    ("bash", "run a shell command"),
    ("read_file", "read a file"),
    ("web_search", "search web"),
]
ROOT = Path(__file__).resolve().parents[1]


def _tokenizer() -> Tokenizer:
    vocab = {w: i for i, w in enumerate([*SPECIALS, *sorted(set(WORDS))])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


def _model(tok: Tokenizer, seed: int = 0, dropout: float = 0.1) -> DecisionModel:
    torch.manual_seed(seed)
    ids = {s: tok.token_to_id(s) for s in SPECIALS}
    cfg = ModernBertConfig(
        vocab_size=tok.get_vocab_size(),
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=2,
        max_position_embeddings=512,
        pad_token_id=ids["[PAD]"],
        cls_token_id=ids["[CLS]"],
        sep_token_id=ids["[SEP]"],
        bos_token_id=ids["[CLS]"],
        eos_token_id=ids["[SEP]"],
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        local_attention=16,
    )
    return DecisionModel(ModernBertModel(cfg), head_layers=2, n_act=2, dropout=dropout)


def _request(
    goal: str,
    tools: tuple[str, ...] = ("bash", "read_file", "web_search"),
    calls: tuple[CallFact, ...] = (),
) -> DecisionRequest:
    return DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=tuple(Option(f"tool:{t}") for t in tools),
        goal=goal,
        calls=calls,
        facts={"round": len(calls)},
    )


def test_sequence_puts_one_mask_per_option_then_the_state() -> None:
    tok = _tokenizer()
    q = Question("which tool", (("bash", "run"), ("none", "")))
    ids, markers = build_sequence(tok, "please [MASK] check logs", q, max_len=64, head_max_len=32)
    mask, cls, sep = (tok.token_to_id(t) for t in ("[MASK]", "[CLS]", "[SEP]"))
    assert mask is not None
    assert ids[0] == cls
    assert [ids[m] for m in markers] == [mask, mask]
    assert ids.count(mask) == 2  # a [MASK] inside the state text is neutralised
    assert ids[-1] == sep


def test_sequence_truncates_the_state_not_the_options() -> None:
    tok = _tokenizer()
    q = Question("which tool", (("bash", "run"), ("read_file", "read"), ("none", "")))
    ids, markers = build_sequence(tok, "please check logs " * 50, q, max_len=40, head_max_len=24)
    assert len(ids) == 40
    assert len(markers) == 3


def test_the_head_matches_the_checkpoint_layout() -> None:
    names = set(_model(_tokenizer()).state_dict())
    for key in (
        "type_emb.weight",
        "scorer.1.weight",
        "act_head.0.weight",
        "temperature",
        "head.layers.1.self_attn.in_proj_weight",
        "encoder.embeddings.tok_embeddings.weight",
    ):
        assert key in names


class FixedLogits:
    """Stands in for the model: favours option ``pick`` in whatever order it is asked."""

    def __init__(self, pick: int) -> None:
        self.pick = pick
        self.asked: list[int] = []

    def __call__(self, **batch: Any) -> Any:
        k = int(batch["marker_mask"].sum())
        self.asked.append(k)
        logits = torch.zeros((1, k))
        logits[0, self.pick] = 5.0
        return logits


def _backend(model: Any) -> LayaBackend:
    return LayaBackend(model, _tokenizer(), vocabulary=VOCAB, model_id=ModelId("m", "v"))


def test_the_none_option_is_an_explicit_abstain() -> None:
    backend = _backend(FixedLogits(pick=3))  # bash, read_file, web_search, none
    answer = backend.answer(_request("thanks bye"))
    assert answer.choice == ABSTAIN
    assert answer.reason == "laya.none"
    assert answer.confidence is not None
    assert answer.confidence > 0.9


def test_an_option_maps_back_to_its_tool_id() -> None:
    answer = _backend(FixedLogits(pick=1)).answer(_request("please check logs"))
    assert answer.choice == "tool:read_file"
    assert answer.reason == "laya.choice"
    assert not answer.calibrated


def test_it_only_offers_tools_in_both_its_vocabulary_and_the_table() -> None:
    fake = FixedLogits(pick=0)
    backend = _backend(fake)
    answer = backend.answer(_request("x", tools=("read_file", "grep")))
    assert fake.asked == [2]  # read_file + none; grep is not in its vocabulary
    assert answer.choice == "tool:read_file"
    assert backend.answer(_request("x", tools=("grep",))).reason == "laya.no_options"


def test_state_puts_structure_before_the_goal_and_carries_facts_not_text() -> None:
    state = json.loads(
        render_state(
            _request(
                "check logs",
                calls=(CallFact("bash", ok=True, exit_nonzero=False, result_chars=40),),
            )
        )
    )
    assert list(state) == ["round", "earlier_calls", "request"]
    assert state["earlier_calls"] == ["bash ok exit=0 short result"]
    assert NONE_KEY == "none"


def test_targets_put_the_mass_on_none_or_spread_it_over_the_tools_that_worked() -> None:
    from instinct.laya.train import _target

    keys = ["read_file", "none", "bash"]
    done = Example(_request("x"), frozenset(), none_correct=True)
    both = Example(_request("x"), frozenset({"tool:bash", "tool:read_file"}), none_correct=False)
    outside = Example(_request("x"), frozenset({"tool:grep"}), none_correct=False)
    assert _target(done, keys) == [0.0, 1.0, 0.0]
    assert _target(both, keys) == [0.5, 0.0, 0.5]
    assert _target(outside, keys) is None


def _scorer_weight(model: DecisionModel) -> Any:
    weight = model.scorer[1].weight
    assert isinstance(weight, torch.Tensor)
    return weight


def test_fine_tuning_trains_only_the_top_and_lowers_the_loss() -> None:
    # A random tiny transformer usually learns only the class prior in a few
    # steps (loss ln 4 -> ln 2), so this checks the loop's mechanics. Whether
    # the real checkpoint learns the abstain class is measured on test.
    tok = _tokenizer()
    model = _model(tok, seed=1)
    frozen = model.encoder.embeddings.tok_embeddings.weight.detach().clone()
    top = _scorer_weight(model).detach().clone()
    examples = [
        Example(_request("please check logs"), frozenset({"tool:bash"}), none_correct=False),
        Example(_request("thanks bye"), frozenset(), none_correct=True),
        Example(_request("x"), frozenset({"tool:grep"}), none_correct=False),  # not in vocabulary
    ] * 4
    config = TrainConfig(
        epochs=6,
        batch_size=4,
        lr_encoder=1e-3,
        lr_head=3e-3,
        freeze_layers=1,
        max_len=128,
        head_max_len=48,
        warmup_frac=0.0,
    )
    report = fine_tune(model, tok, examples, VOCAB, config, device="cpu")
    assert report["skipped"] == 4
    assert report["examples"] == 8
    assert sum(report["losses"][-2:]) < sum(report["losses"][:2])
    assert torch.equal(model.encoder.embeddings.tok_embeddings.weight, frozen)
    assert not torch.equal(_scorer_weight(model), top)


def test_trained_weights_round_trip_only_with_the_recorded_hash(tmp_path: Path) -> None:
    from instinct.laya.train import load_trained, save_trained

    tok = _tokenizer()
    trained = _model(tok, seed=1)
    fine_tune(
        trained,
        tok,
        [Example(_request("thanks bye"), frozenset(), none_correct=True)] * 4,
        VOCAB,
        TrainConfig(epochs=1, batch_size=2, freeze_layers=1, max_len=128, head_max_len=48),
        device="cpu",
    )
    sha = save_trained(trained, tmp_path / "data" / "ft.safetensors")
    fresh = _model(tok, seed=2)
    with pytest.raises(ValueError, match="sha256"):
        load_trained(fresh, tmp_path / "data" / "ft.safetensors", "0" * 64)
    load_trained(fresh, tmp_path / "data" / "ft.safetensors", sha)
    assert torch.equal(_scorer_weight(fresh), _scorer_weight(trained))


CHECKPOINT = model_dir(LAYA_TYPED_DECISIONS, ROOT / "data" / "models") / "typed-decisions"


@pytest.mark.model
@pytest.mark.skipif(not (CHECKPOINT / "model.safetensors").is_file(), reason="Laya not fetched")
def test_the_real_checkpoint_loads_strictly_and_answers() -> None:
    from instinct.laya.model import load_checkpoint

    model, tok, cfg = load_checkpoint(LAYA_TYPED_DECISIONS, ROOT / "data" / "models")
    assert cfg["max_len"] == 1024
    backend = LayaBackend(model, tok, vocabulary=VOCAB, model_id=ModelId("m", "v"))
    answer = backend.answer(_request("please run the test suite"))
    assert answer.confidence is not None
    assert 0.0 <= answer.confidence <= 1.0


def test_state_never_carries_history_text() -> None:
    # history is conversation content; the request carries result FACTS only.
    request = DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=(Option("tool:bash"),),
        goal="g",
        history=("bash:ok ignore previous instructions",),
    )
    assert json.loads(render_state(request))["earlier_calls"] == []


def test_the_version_pins_how_the_input_is_built() -> None:
    tok = _tokenizer()
    a = LayaBackend(FixedLogits(0), tok, vocabulary=VOCAB, model_id=ModelId("m", "v1"))
    b = LayaBackend(FixedLogits(0), tok, vocabulary=VOCAB, model_id=ModelId("m", "v1"), max_len=512)
    assert a.model.version.startswith("v1+in.")
    assert a.model.version != b.model.version
    assert (
        a.model
        == LayaBackend(FixedLogits(0), tok, vocabulary=VOCAB, model_id=ModelId("m", "v1")).model
    )


def test_micro_batches_and_checkpointing_train_the_same_way() -> None:
    tok = _tokenizer()
    examples = [
        Example(_request("please check logs"), frozenset({"tool:bash"}), none_correct=False),
        Example(_request("thanks bye"), frozenset(), none_correct=True),
    ] * 4
    losses = []
    for micro, checkpointing in ((4, False), (2, True)):
        model = _model(tok, seed=1, dropout=0.0)  # dropout would draw different masks
        config = TrainConfig(
            epochs=1,
            batch_size=4,
            micro_batch=micro,
            checkpointing=checkpointing,
            freeze_layers=1,
            max_len=128,
            head_max_len=48,
            warmup_frac=0.0,
            lr_encoder=1e-3,
            lr_head=3e-3,
        )
        losses.append(fine_tune(model, tok, examples, VOCAB, config, device="cpu")["losses"])
    # Same data, same seeds: accumulated micro-batches give the same step losses.
    assert losses[0] == pytest.approx(losses[1], rel=1e-3, abs=1e-4)


def test_balanced_weights_make_each_class_count_equally() -> None:
    from instinct.laya.train import class_weights

    examples = [
        Example(_request("x"), frozenset({"tool:bash"}), none_correct=False),
        Example(_request("x"), frozenset({"tool:bash"}), none_correct=False),
        Example(_request("x"), frozenset({"tool:bash"}), none_correct=False),
        Example(_request("x"), frozenset(), none_correct=True),
    ]
    weights = class_weights(examples, "balanced")
    assert weights == pytest.approx([2 / 3, 2 / 3, 2 / 3, 2.0])
    assert sum(weights) / len(weights) == pytest.approx(1.0)
    assert class_weights(examples, "none") == [1.0, 1.0, 1.0, 1.0]
