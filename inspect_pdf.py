import fitz  # PyMuPDF
import sys

path = sys.argv[1]
doc = fitz.open(path)

print(f"Pages : {len(doc)}")
print(f"Métadonnées : {doc.metadata}")

vides = [i + 1 for i, p in enumerate(doc) if len(p.get_text().strip()) < 50]
print(f"Pages quasi vides : {vides}")

toc = doc.get_toc()
print(f"Entrées de la table des matières : {len(toc)}")
for niveau, titre, page in toc[:20]:
    print("  " * (niveau - 1) + f"{titre} (p.{page})")

for n in [0, 4, len(doc) // 2]:
    print(f"\n--- Page {n + 1} ---")
    print(doc[n].get_text()[:800])

n_tables = sum(len(p.find_tables().tables) for p in doc)
print(f"\nTableaux détectés : {n_tables}")