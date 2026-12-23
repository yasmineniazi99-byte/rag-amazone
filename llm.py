import json

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
from config import LLM_MODEL as MODEL  # modèle choisi dans config.py


def ask(prompt: str, system: str = "", max_tokens: int = 200, on_token=None) -> str:
    """Interroge Ollama. Si on_token est fourni, la réponse est lue au fil de l'eau
    et on_token(texte_partiel) est appelé à chaque morceau reçu."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": on_token is not None,
        "keep_alive": "30m",        # garde le modèle en mémoire entre deux questions
        "options": {
            "temperature": 0,
            "num_ctx": 3072,
            "num_predict": max_tokens,
        },
    }
    if on_token is None:
        r = requests.post(OLLAMA_URL, json=payload, timeout=600)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    text = ""
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                text += piece
                on_token(text)
            if chunk.get("done"):
                break
    return text.strip()


def warmup():
    """Charge le modèle en mémoire à l'avance (évite 10 à 30 s sur la première question)."""
    ask("Hi", max_tokens=1)


if __name__ == "__main__":
    import time
    t = time.time()
    print(ask("Réponds en une phrase : qu'est-ce qu'un trustee dans un contrat d'émission obligataire ?"))
    print(f"\n({time.time() - t:.1f} s)")