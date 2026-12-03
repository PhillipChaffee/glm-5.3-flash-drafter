"""Render reviewed user turns with committed engine replies; record offline continuity reviews."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from gpu.modal_workers.calibration_contract import (
    ASSETS,
    MAX_PROMPT,
    Json,
    canonical,
    file_sha,
    ids_sha,
    put_json,
    read_json,
    require,
    sha,
)

if TYPE_CHECKING:
    from gpu.modal_workers.calibration_contract import Turn

_ASSISTANT_THINK = [154828, 154841]
_END_THINK = 154842
_OBSERVATION = 154829
_REVIEW_BYTES = 4096
_STANDALONE = {
    "What is a proton made of?",
    "What is the electric charge of down quark?",
}
_LINE_COUNT = (
    "Use Unix shell to write a program that counts the number of lines in a given text file."
)
_REDIRECT = (
    "Can you also show me how to write the count into a new file, "
    "instead of just displaying it in the terminal?"
)


class HistoryHoldError(ValueError):
    """The accepted prefix cannot safely be rendered or requires a semantic review."""

    def __init__(self, reason: str, packet: Json | None = None) -> None:
        """Retain a review packet only for a structurally valid prompt."""
        super().__init__(reason)
        self.packet = packet


def _must(valid: bool, reason: str) -> None:  # noqa: FBT001 - assertion predicate
    if not valid:
        raise HistoryHoldError(reason)


@dataclass(frozen=True)
class Prompt:
    """The new prompt IDs, the durable ancestors and the semantic decision used."""

    ids: list[int]
    parents: list[str]
    continuity: str


class Renderer:
    """Use only pinned, local assets; do not decode through replacement characters."""

    def __init__(self, assets: Path) -> None:
        """Authenticate the assets before compiling the pinned GLM chat template."""
        for name, expected in ASSETS.items():
            require(file_sha(assets / name) == expected, f"Wrong pinned renderer asset: {name}")
        self.tokenizer = import_module("tokenizers").Tokenizer.from_file(
            str(assets / "tokenizer.json")
        )
        require(
            self.tokenizer.truncation is None and self.tokenizer.padding is None,
            "Tokenizer has truncation or padding enabled.",
        )
        environment = import_module("jinja2.sandbox").ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        self.template = environment.from_string((assets / "chat_template.jinja").read_text("utf-8"))
        self.special = {t.content for t in self.tokenizer.get_added_tokens_decoder().values()}
        printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
        self.byte_of = {chr(i): i for i in printable}
        self.byte_of.update(
            {chr(256 + k): v for k, v in enumerate(i for i in range(256) if i not in printable)}
        )

    def _decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=False))

    def _strict_text(self, ids: list[int]) -> str:
        pieces = [self.tokenizer.id_to_token(i) for i in ids]
        _must(
            all(p is not None and p not in self.special for p in pieces), "Generated control token."
        )
        try:
            text = bytes(self.byte_of[c] for p in pieces for c in p).decode("utf-8", "strict")
        except (KeyError, UnicodeDecodeError) as exc:
            msg = "Cannot certify UTF-8 of generated history."
            raise HistoryHoldError(msg) from exc
        _must(
            self._decode(ids) == text and not any(c in text for c in self.special),
            "Ambiguous generated text or control literal.",
        )
        return text

    def _reply(self, raw: Json) -> dict[str, str]:
        ids = raw["output_token_ids"]
        _must(ids[-1] != _OBSERVATION, "Tool continuation cannot precede a reviewed user turn.")
        _must(ids[:-1].count(_END_THINK) == 1, "Ambiguous reasoning boundary.")
        split = ids.index(_END_THINK)
        reasoning, visible = self._strict_text(ids[:split]), self._strict_text(ids[split + 1 : -1])
        _must(
            bool(visible.strip()) and self._decode(ids[:-1]) == reasoning + "</think>" + visible,
            "Missing visible reply or inconsistent assistant boundary.",
        )
        return {"role": "assistant", "reasoning_content": reasoning, "content": visible}

    def _user_prompt(self, messages: list[dict[str, str]], user: str) -> tuple[str, list[int]]:
        _must(
            not any(marker in user for marker in self.special),
            "User text contains a control literal.",
        )
        messages.append({"role": "user", "content": user})
        rendered = str(
            self.template.render(
                messages=messages,
                tools=None,
                add_generation_prompt=True,
                reasoning_effort="max",
                clear_thinking=False,
            )
        )
        ids = list(self.tokenizer.encode(rendered, add_special_tokens=False).ids)
        _must(
            self._decode(ids) == rendered and ids[-2:] == _ASSISTANT_THINK,
            "Pinned render lost a text or role boundary.",
        )
        _must(len(ids) <= MAX_PROMPT, "Context cannot reserve the full frozen output.")
        return rendered, ids

    def prepare(
        self,
        prefix: list[Turn],
        ancestors: list[tuple[str, Json]],
        *,
        owner: Json,
        decision: Json | None,
    ) -> Prompt:
        """Replay all prior engine prompts, then check the meaning of this reviewed follow-up."""
        require(len(ancestors) + 1 == len(prefix), "Missing accepted ancestor.")
        messages: list[dict[str, str]] = []
        rendered, ids = self._user_prompt(messages, prefix[0].user_content)
        require(
            ids == prefix[0].offline_opening_ids, "Frozen opening IDs differ from pinned render."
        )
        for (_, raw), turn in zip(ancestors, prefix[1:], strict=True):
            require(raw["prompt_token_ids"] == ids, "Committed predecessor prompt differs.")
            reply = self._reply(raw)
            messages.append(reply)
            expected = (
                rendered
                + reply["reasoning_content"]
                + "</think>"
                + reply["content"].strip()
                + "<|user|>"
                + turn.user_content
                + "<|assistant|><think>"
            )
            rendered, ids = self._user_prompt(messages, turn.user_content)
            _must(rendered == expected, "Template changed the certified reply history.")
        parents = [digest for digest, _ in ancestors]
        witness = "opening"
        if parents:
            packet = {
                "owner": owner,
                "address": prefix[-1].address(),
                "parents": parents,
                "messages": messages,
                "prompt_ids_sha256": ids_sha(ids),
            }
            witness = _continuity(packet, decision)
        return Prompt(ids, parents, witness)


def _continuity(packet: Json, decision: Json | None) -> str:
    messages = packet["messages"]
    user, prior = messages[-1]["content"], messages[-2]["content"].strip()
    # Both whole questions were reviewed as standalone: neither asserts a fact about the reply.
    if user in _STANDALONE:
        return "reviewed-self-contained-question"
    if (
        messages[-3]["content"] == _LINE_COUNT
        and user == _REDIRECT
        and re.fullmatch(r'```(?:sh|bash)?\nwc -l (?:< )?"\$1"\n```', prior)
    ):
        return "visible-program-counts-lines-to-stdout"
    if decision is None:
        msg = "Semantic continuity needs offline review."
        raise HistoryHoldError(msg, packet)
    require(
        decision["packet_sha256"] == sha(canonical(packet) + b"\n")
        and decision["reviewer"].strip()
        and decision["reason"].strip(),
        "Stale or empty review.",
    )
    require(decision["decision"] in ("approve", "reject"), "Unknown continuity decision.")
    if decision["decision"] == "reject":
        msg = "Offline reviewer rejected semantic continuity."
        raise HistoryHoldError(msg, packet)
    return "offline-review:" + sha(canonical(decision))


def review_hold(packet_path: Path, decision: str, reviewer: str, reason: str) -> None:
    """Bind an immutable human decision to one structurally valid prompt and its actual history."""
    path = packet_path.resolve(strict=True)
    require(
        path.name == "review-packet.json" and decision in ("approve", "reject"),
        "Expected a review packet and approve/reject.",
    )
    packet = read_json(path)
    require(bool(packet["parents"]) and bool(reviewer.strip() and reason.strip()), "Empty review.")
    review = {
        "packet_sha256": file_sha(path),
        "decision": decision,
        "reviewer": reviewer,
        "reason": reason,
    }
    # All 46 possible review decisions together must fit in the host tracking reserve.
    require(len(canonical(review)) < _REVIEW_BYTES, "Review receipt exceeds 4 KiB.")
    put_json(path.with_name("review.json"), review)


def main() -> None:
    """Record a review for upload beside the original review packet before resuming its shard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("decision", choices=["approve", "reject"])
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    review_hold(args.packet, args.decision, args.reviewer, args.reason)


if __name__ == "__main__":
    main()
