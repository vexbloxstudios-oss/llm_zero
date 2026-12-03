# tokenizer.py
# Byte-level tokenizer: every byte (0-255) is a token.
# No BPE, no vocab file, no dependencies.

def encode(text: str) -> list[int]:
    """Convert a string to a list of integer token IDs (one per UTF-8 byte)."""
    return list(text.encode("utf-8"))

def decode(tokens: list[int]) -> str:
    """Convert a list of integer token IDs back to a string."""
    return bytes(tokens).decode("utf-8", errors="replace")

# The vocabulary is fixed: all 256 possible byte values.
VOCAB_SIZE = 256

if __name__ == "__main__":
    s = "hello, world"
    ids = encode(s)
    print("encoded:", ids)
    print("decoded:", decode(ids))
    assert decode(encode(s)) == s
    print("tokenizer OK")