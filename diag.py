import pymupdf, re, sys

doc = pymupdf.open(sys.argv[1])
re_head = re.compile(r"^(ARTICLE\s+([IVXLC]+|\d+)\b|Section\s+\d+\.\d+\.)", re.I)

for page in doc:
    lines = [l.strip() for l in page.get_text().split("\n") if l.strip()]
    lines = [l for l in lines if l != "Table of Contents" and not re.fullmatch(r"\d{1,3}", l)]
    n_head = sum(1 for l in lines if re_head.match(l))
    first = lines[0][:70] if lines else "(vide)"
    print(f"p.{page.number + 1:3d} | titres: {n_head:2d} | {first}")