import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SPLICE = re.compile(rb'\\\r?\n')
TOKENS = re.compile(
    rb'R"([^\s()\\]{0,16})\(.*?\)\1"'
    rb'|"(?:\\.|[^"\\\n])*"|(?<![0-9a-zA-Z_])(?:u8|[uUL])?\'(?:\\.|[^\'\\\n])*\''
    rb'|(?P<comment>//[^\n]*|/\*.*?(?:\*/|\Z))',
    re.S,
)
EXTENSIONS = {".h", ".hh", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh", ".inl", ".inc"}


def comments(data):
    offsets, removed = [], 0
    for splice in SPLICE.finditer(data):
        offsets.append(splice.start() - removed)
        removed += len(splice[0])
    text = SPLICE.sub(b'', data)
    for token in TOKENS.finditer(text):
        value = token["comment"]
        if value is not None:
            yield value, text.count(b'\n', 0, token.start()) + bisect_right(offsets, token.start()) + 1


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Check tracked C++ and CUDA changes for new comments.")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    base = git("rev-parse", "--verify", "--end-of-options", args.base + "^{tree}").strip().decode()
    options = ["--cached"] if args.cached else []
    delta = git("diff", *options, "--no-renames", "--name-status", "-z", "--diff-filter=AMT",
                base, "--", "applications", "common", "precision", "tool").split(b"\0")
    count = errors = 0
    for status, raw in zip(delta[::2], delta[1::2]):
        name = raw.decode("utf8", "surrogateescape")
        if Path(name).suffix.lower() not in EXTENSIONS:
            continue
        count += 1
        before = b"" if status == b"A" else git("show", base + ":" + name)
        after = git("show", ":" + name) if args.cached else (ROOT / name).read_bytes()
        old = Counter(value for value, _ in comments(before))
        for value, line in comments(after):
            if old[value]:
                old[value] -= 1
            else:
                print(f"{name}:{line}: new comment", file=sys.stderr)
                errors += 1
    print(f"{count} source files checked, {errors} new comments")
    return int(errors != 0)


if __name__ == "__main__":
    sys.exit(main())
