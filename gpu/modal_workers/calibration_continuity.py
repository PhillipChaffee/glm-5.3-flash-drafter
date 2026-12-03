"""Source-specific, static checks on visible replies. An inconclusive result needs review."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

CONTINUITY_POLICY = "reviewed-batch001-visible-artifacts-v2"
# retry-02/followup-review.json binds this exact visible answer to a reviewed program
# and a separately verified sample-output fence. No diagnostic record is admitted.
_REVIEWED_FORTRAN_REPLY = "3cf2b2b48711d0238d241b69893bf7379357b6ef6b712c28a2a9eae69d19207f"
_REVIEWED_FORTRAN_PROGRAM = "d27d7d62c52e82dbf8ee4151c395ccc68342d62610f552d5ccdb80a0614cd90f"
_STANDALONE = {
    "What is a proton made of?",
    "What is the electric charge of down quark?",
    "Could you also explain why recursion is useful in calculating factorials?",
    (
        "Oh, I see. So how can I determine the pH of the soil in my garden? "
        "Is there a test kit or something I can use?"
    ),
    (
        "How do bats differentiate between different objects or prey based on the echoes "
        "they receive through echolocation? Couldn't multiple objects reflect similar sounds "
        "back to the bat?"
    ),
    (
        "That's really interesting! Are there any specific animals that have adapted in "
        "unique ways to live in saltwater?"
    ),
    (
        "I've always wondered why some animals can survive in both saltwater and freshwater "
        "while others can't. Do you know why?"
    ),
    (
        "Ah, I see. So do farmers have to adjust their farming techniques based on the type "
        "of soil they have?"
    ),
    "That makes sense! Are there any specific crops that grow better in certain types of soils?",
    (
        "Can you provide additional information about the potential economic impacts of extreme "
        "weather events caused by climate change?"
    ),
}
_LINE_COUNT = (
    "Use Unix shell to write a program that counts the number of lines in a given text file."
)
_REDIRECT = (
    "Can you also show me how to write the count into a new file, "
    "instead of just displaying it in the terminal?"
)


@dataclass(frozen=True)
class _Fence:
    tag: str
    code: str
    preamble: str


def _fences(text: str) -> list[_Fence]:
    blocks = []
    end = 0
    for match in re.finditer(r"(?ms)^```([\w+-]*)[ \t]*\r?\n(.*?)^```[ \t]*(?:\r?$)", text):
        preamble = text[end : match.start()]
        if "```" in preamble or "```" in match[2]:
            return []
        blocks.append(_Fence(match[1].lower(), match[2], preamble))
        end = match.end()
    return [] if "```" in text[end:] or "~~~" in text else blocks


def _numeric_example(block: _Fence) -> bool:
    if block.tag not in ("", "text", "output") or not re.search(
        r"(?i)(?:sample|example) output\s*:?\s*$", block.preamble
    ):
        return False
    lines = block.code.strip().splitlines()
    numeric = r"[-+]?\d+(?:\.\d+)?"
    numbers = rf"\s*(?:\d+:\s*)?{numeric}(?:[ \t]+{numeric})*\s*"
    data = [
        line
        for line in lines
        if not re.fullmatch(r"(?i)\s*(?:sorted random numbers in \[0, 100\]:|-+|\.{3})\s*", line)
    ]
    return bool(data) and all(re.fullmatch(numbers, line) for line in data)


def _fortran_array(program: str) -> bool:
    source = re.sub(
        r"""'(?:''|[^'\n])*'|"(?:""|[^"\n])*"|![^\n]*""",
        lambda m: "" if m[0].startswith("!") else "@",
        program.lower(),
    )
    lines = [s.strip() for s in re.split(r"[;\n]", source) if s.strip()]
    if not lines or not (name := re.fullmatch(r"program\s+(\w+)", lines[0])):
        return False
    if not re.fullmatch(rf"end\s*program(?:\s+{name[1]})?", lines[-1]):
        return False
    sizes = {"50"}
    arrays = []
    statements = []
    for line in lines[1:-1]:
        if param := re.fullmatch(r"integer\s*,\s*parameter\s*::\s*(\w+)\s*=\s*50", line):
            sizes.add(param[1])
        elif arr := re.fullmatch(r"real\s*(?:::\s*)?(\w+)\s*\(\s*(\w+)\s*\)", line):
            arrays.append((arr[1], arr[2]))
        elif not re.fullmatch(
            r"implicit\s+none|(?:real|integer)\s*(?:::\s*)?[a-z]\w*(?:\s*,\s*\w+)*", line
        ):
            statements.append(line)
    return any(
        size in sizes and _generates_and_prints(statements, arr, size) for arr, size in arrays
    )


def _generates_and_prints(statements: list[str], arr: str, size: str) -> bool:
    # Match the whole executable section: a quoted/commented/conditional call, printing
    # a different array, overwriting the values, or writing a file is not a witness.
    code = "\n".join(statements)
    code = re.sub(r"^call\s+random_seed\s*\(\s*\)\n", "", code)
    code = re.sub(r"(?m)^print\s*\*\s*,\s*@\n", "", code)
    code = _remove_permutation(code, arr, size)
    direct = rf"call\s+random_number\s*\(\s*{arr}\s*\)"
    start = rf"do\s+(?P<i>\w+)\s*=\s*1\s*,\s*{size}\n"
    element = rf"{arr}\s*\(\s*(?P=i)\s*\)"
    item = rf"call\s+random_number\s*\(\s*{element}\s*\)"
    scalar = (
        rf"call\s+random_number\s*\(\s*(?P<tmp>\w+)\s*\)\n"
        rf"{element}\s*=\s*(?P=tmp)(?:\s*\*\s*100(?:\.0)?)?"
    )
    emit = r"(?:print\s*\*\s*,|write\s*\(\s*\*\s*,\s*(?:\*|@)\s*\))\s*"
    end = r"end\s*do"
    generate = rf"(?:{direct}|{start}(?:{item}|{scalar})\n{end})"
    scale = rf"(?:\n{arr}\s*=\s*{arr}\s*\*\s*100(?:\.0)?)?"
    separately = (
        rf"{generate}{scale}\n(?:{emit}{arr}|do\s+(?P<j>\w+)\s*=\s*1\s*,\s*{size}\n"
        rf"{emit}(?:(?P=j)\s*,\s*)?{arr}\s*\(\s*(?P=j)\s*\)\n{end})"
    )
    together = rf"{start}(?:{item}|{scalar})\n{emit}{element}\n{end}"
    return re.fullmatch(separately, code) is not None or re.fullmatch(together, code) is not None


def _remove_permutation(code: str, arr: str, size: str) -> str:
    # A verified three-assignment swap preserves the generated multiset. An arbitrary
    # sort call or code that zeroes the array must not be skipped as if it were a sort.
    left, right = (rf"{arr}\s*\(\s*(?P={index})\s*\)" for index in ("i", "j"))
    loops = (
        rf"(?m)^do\s+(?P<i>\w+)\s*=\s*1\s*,\s*{size}\s*-\s*1\n"
        rf"do\s+(?P<j>\w+)\s*=\s*(?P=i)\s*\+\s*1\s*,\s*{size}\n"
    )
    comparison = rf"{left}\s*(?:>|\.gt\.)\s*{right}|{right}\s*(?:<|\.lt\.)\s*{left}"
    condition = rf"if\s*\(\s*(?:{comparison})\s*\)\s*then\n"
    for first, second in ((left, right), (right, left)):
        swap = (
            rf"(?P<tmp>\w+)\s*=\s*{first}\n{first}\s*=\s*{second}\n"
            rf"{second}\s*=\s*(?P=tmp)\nend\s*if\nend\s*do\nend\s*do\n"
        )
        code = re.sub(loops + condition + swap, "", code)
    return code


def _fortran(blocks: list[_Fence], visible: str) -> str | None:
    if not blocks or blocks[0].tag not in ("fortran", "f90", "f95", ""):
        return None
    examples = blocks[1:]
    if examples and not (len(examples) == 1 and _numeric_example(examples[0])):
        return None
    if hashlib.sha256(visible.encode()).hexdigest() == _REVIEWED_FORTRAN_REPLY:
        return "reviewed-fortran-50-random-values-printed-with-sample-output"
    if re.search(r"\b(?:mean|sum|average|avg)\b", visible, re.IGNORECASE):
        return None
    if hashlib.sha256(blocks[0].code.encode()).hexdigest() == _REVIEWED_FORTRAN_PROGRAM:
        return "reviewed-fortran-50-random-values-printed"
    if _fortran_array(blocks[0].code):
        return "fortran-50-random-values-printed"
    return None


def _without_literals(code: str) -> str:
    # Keep newlines/braces only from actual source. Reject text blocks, nested/unterminated
    # comments and odd quote boundaries instead of interpreting them as executable code.
    if any(s in code for s in ('"""', "'''", "\\u")):
        return ""
    cleaned = re.sub(
        r"""(?s)/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*' """,
        lambda m: " __string__ " if m[0].startswith('"') else " ",
        code,
        flags=re.VERBOSE,
    )
    return "" if any(s in cleaned for s in ("/*", "*/", '"', "'")) else cleaned


def _body(code: str, header: str) -> str | None:
    locations = list(re.finditer(header + r"\s*\{", code))
    if len(locations) != 1:
        return None
    start = locations[0].end()
    depth = 1
    for i, ch in enumerate(code[start:], start=start):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return code[start:i]
    return None


def _constructs_car(main: str, car: str, base: str) -> bool:
    creation = re.match(
        rf"\s*(?:final\s+)?(?:{base}|Car|var)\s+\w+\s*="
        r"\s*new\s+Car\s*\(([^(){};]*)\)\s*;",
        main,
    )
    if creation is None:
        return False
    literals = {"__string__": "String", "true": "boolean", "false": "boolean"}
    args = [a.strip() for a in creation[1].split(",") if a.strip()]
    types = [literals.get(arg, "int" if re.fullmatch(r"-?\d+", arg) else "?") for arg in args]
    if "?" in types:
        return False
    signature = r"\s*,\s*".join(t + r"\s+[A-Za-z_]\w*" for t in types)
    return (
        re.search(
            r"(?:^|[};])\s*(?:(?:public|protected)\s+)?Car\s*\(\s*" + signature + r"\s*\)\s*\{", car
        )
        is not None
    )


def _java_car(code: str) -> bool:
    clean = _without_literals(code)
    header = r"(?:^|[};])\s*(?:public\s+)?(?:final\s+)?class\s+Car\s+extends\s+([A-Za-z_]\w*)"
    declaration = re.search(header, clean)
    if not declaration or clean[: declaration.end()].count("{") != clean[: declaration.end()].count(
        "}"
    ):
        return False
    base_name = declaration[1]
    car = _body(clean, header)
    base = _body(clean, rf"(?:^|[}};])\s*(?:public\s+)?(?:abstract\s+)?class\s+{base_name}\b")
    if car is None or base is None or re.search(r"\b(?:throw|abstract)\b", car + base):
        return False
    # A concrete subclass with a public no-arg constructor and an accessible no-arg
    # base constructor can be instantiated even when no example has been given yet.
    no_args = r"\s*\(\s*\)\s*\{\s*(?:super\s*\(\s*\)\s*;)?\s*\}"
    implicit_base = not re.search(rf"\b{base_name}\s*\(", base)
    if implicit_base and (
        not car.strip() or re.fullmatch(r"\s*public\s+Car" + no_args + r"\s*", car)
    ):
        return True
    main = _body(clean, r"\bpublic\s+static\s+void\s+main\s*\(\s*String\s*\[\s*\]\s*\w+\s*\)")
    if main is None:
        return False
    # A directly constructed concrete Car, not a comment, a declaration alone, or dead branch.
    return _constructs_car(main, car, base_name)


def _dart_factorial(code: str) -> bool:
    clean = _without_literals(code)
    signature = re.search(r"\bint\s+factorial\s*\(\s*int\s+(\w+)\s*\)", clean)
    if not signature:
        return False
    arg = re.escape(signature[1])
    body = _body(clean, re.escape(signature[0]))
    main = _body(clean, r"\b(?:void\s+)?main\s*\(\s*\)")
    if body is None or main is None:
        return False
    guard = rf"{arg}\s*(?:<=\s*1|==\s*0(?:\s*\|\|\s*{arg}\s*==\s*1)?|<\s*2)"
    recurse = rf"{arg}\s*\*\s*factorial\s*\(\s*{arg}\s*-\s*1\s*\)"
    base_case = rf"if\s*\(\s*{guard}\s*\)\s*(?:return\s+1\s*;|\{{\s*return\s+1\s*;\s*\}})"
    body_matches = re.fullmatch(
        rf"\s*{base_case}\s*(?:return\s+{recurse}\s*;|else\s*\{{\s*return\s+{recurse}\s*;\s*\}})\s*",
        body,
    )
    invocation = (
        r"\s*(?:(?:final|int)\s+(?P<var>\w+)\s*=\s*\d+\s*;\s*)?"
        r"print\s*\(\s*factorial\s*\(\s*(?:[0-9]+|(?P=var))\s*\)\s*\)\s*;\s*"
    )
    return bool(body_matches and re.fullmatch(invocation, main))


def _shell_count(code: str) -> bool:
    lines = [s.strip() for s in code.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    if lines and lines[0] in ("set -e", "set -eu", "set -euo pipefail"):
        lines.pop(0)
    variable = "1"
    if lines and (assignment := re.fullmatch(r'(\w+)=(?:"\$1"|\$1)', lines[0])):
        variable = assignment[1]
        lines.pop(0)
    source = rf'"\${variable}"'
    cmd = rf"wc\s+-l\s+(?:<\s*)?{source}"
    if len(lines) == 1:
        return re.fullmatch(cmd, lines[0]) is not None
    if len(lines[1:]) != 1:
        return False
    count = re.fullmatch(rf"(\w+)=\$\(\s*{cmd}\s*\)", lines[0])
    return bool(count and re.fullmatch(rf'echo\s+"[\w :.-]*\${count[1]}"', lines[1]))


def visible_witness(address: Mapping[str, object], messages: list[dict[str, str]]) -> str | None:
    """Return the source-specific continuity proof or leave the turn for a bound offline review."""
    user = messages[-1]["content"]
    if user in _STANDALONE:
        return "reviewed-self-contained-question"
    visible = messages[-2]["content"]
    blocks = _fences(visible.strip())
    key = address["source_row"], address["user_ordinal"]
    if key == (1067826, 1):
        return _fortran(blocks, visible)
    if len(blocks) != 1:
        return None
    block = blocks[0]
    if key == (1221746, 1) and block.tag == "java" and _java_car(block.code):
        return "visible-instantiable-java-car-subclass"
    if key == (1105950, 1) and block.tag == "dart" and _dart_factorial(block.code):
        return "visible-dart-factorial-recurses-to-base-case"
    if (
        messages[-3]["content"] == _LINE_COUNT
        and user == _REDIRECT
        and block.tag in ("sh", "bash", "shell", "")
        and _shell_count(block.code)
    ):
        return "visible-program-counts-lines-to-stdout"
    return None
