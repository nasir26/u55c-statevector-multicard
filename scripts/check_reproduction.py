"""Compare regenerated outputs with the committed ones (git HEAD).

Text and data files byte for byte; PDF figures by content (every drawing stream and object), ignoring creation dates
and byte offsets.
Exits non-zero on any difference.
"""
import os
import re
import subprocess
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = ["paper/generated", "figures"]


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], check=True, capture_output=True).stdout


def pdf_objects(data):
    out = []
    for m in re.finditer(rb"(\d+) 0 obj\s*(.*?)endobj", data, re.S):
        body = m.group(2)
        if b"/CreationDate" in body or b"/Producer" in body:
            continue
        s = re.search(rb"stream\r?\n(.*?)\r?\nendstream", body, re.S)
        if s:
            raw = s.group(1)
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                pass
            out.append(re.sub(rb"/Length \d+", b"", body[: s.start()]).strip() + b"|" + raw)
        else:
            out.append(body.strip())
    return out


def main():
    files = git("ls-files", "--", *DIRS).decode().split()
    failures = []
    for path in files:
        committed = git("show", f"HEAD:{path}")
        current = open(os.path.join(ROOT, path), "rb").read()
        if committed != current and not (path.endswith(".pdf") and pdf_objects(committed) == pdf_objects(current)):
            failures.append(path)
    for name in sorted(os.listdir(os.path.join(ROOT, "paper", "manuscript", "figures"))):
        a = open(os.path.join(ROOT, "paper", "manuscript", "figures", name), "rb").read()
        b = open(os.path.join(ROOT, "figures", name), "rb").read()
        if pdf_objects(a) != pdf_objects(b):
            failures.append(f"paper/manuscript/figures/{name} is not the figure in figures/")
    print(f"compared {len(files)} files (text byte for byte, figures by content)")
    for f in failures:
        print("FAIL", f, "differs from the committed version")
    print("reproduction check:", "FAILED" if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
