# QAT training corpus

`scripts/qat_long.sh` distills the weight-only-ternary SmolLM2-135M graph
against the frozen FP32 teacher using the soft-target KL loss. QAT only needs
**representative English text** — it makes the quantized weights mimic the FP32
teacher's logits on typical inputs; it does not teach the language from scratch.

## Default corpus

Path: `/tmp/opencode/corpus/corpus_clean.txt` (override with `QAT_CORPUS`).

It was assembled from four public-domain Project Gutenberg books (~460K tokens):

- Alice's Adventures in Wonderland (`alice.txt`)
- Pride and Prejudice (`pride.txt`)
- The Adventures of Sherlock Holmes (`sherlock.txt`)
- Frankenstein (`frankenstein.txt`)

The Gutenberg header/footer boilerplate (the `*** START/END OF THE PROJECT
GUTENBERG EBOOK ***` blocks) was stripped, leaving clean prose.

## Regenerating it

```bash
mkdir -p /tmp/opencode/corpus && cd /tmp/opencode/corpus
curl -sL https://www.gutenberg.org/files/11/11-0.txt      -o alice.txt
curl -sL https://www.gutenberg.org/files/1342/1342-0.txt  -o pride.txt
curl -sL https://www.gutenberg.org/files/1661/1661-0.txt  -o sherlock.txt
curl -sL https://www.gutenberg.org/cache/epub/84/pg84.txt -o frankenstein.txt
python3 - <<'EOF'
import re
parts = []
for f in ["alice.txt","pride.txt","sherlock.txt","frankenstein.txt"]:
    s = open(f, encoding="utf-8", errors="replace").read()
    m = re.search(r"\*\*\* START OF (THIS|THE) PROJECT GUTENBERG", s)
    if m: s = s[m.start():]
    m = re.search(r"\*\*\* END OF (THIS|THE) PROJECT GUTENBERG", s)
    if m: s = s[:m.start()]
    parts.append(s)
full = re.sub(r"[ \t]+", " ", "\n\n".join(parts))
open("corpus_clean.txt","w",encoding="utf-8").write(full)
EOF
```

Any plain-text file works — a larger, more diverse corpus (or one closer to
your target domain) generally helps convergence.
