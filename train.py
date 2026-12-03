# train.py
from tensor import Value
from model import MLP

# 1. Load Data
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Setup Model
CONTEXT = 3
VOCAB_SIZE = 128 
n = MLP(CONTEXT * VOCAB_SIZE, [16, VOCAB_SIZE]) # Smaller hidden layer for speed

def train(epochs=5):
    X, Y = [], []
    for i in range(len(text) - CONTEXT):
        context = text[i:i+CONTEXT]
        target = text[i+CONTEXT]
        
        # One-hot encode context
        x_vec = []
        for char in context:
            vec = [0.0] * VOCAB_SIZE
            vec[ord(char) % VOCAB_SIZE] = 1.0
            x_vec.extend(vec)
            
        # Target index
        target_idx = ord(target) % VOCAB_SIZE
        X.append((x_vec, target_idx))

    print(f"Training on {len(X)} examples...", flush=True)

    for epoch in range(epochs):
        total_loss = 0.0
        for x, target_idx in X:
            # Forward pass
            out = n(x)
            
            # FAST CROSS-ENTROPY LOSS
            # Instead of logging all 128 classes, we only log the correct one.
            # This makes training instantly fast.
            loss = -out[target_idx].log()
            total_loss += loss.data
            
            # Backward pass
            n.zero_grad()
            loss.backward()
            
            # Update weights (SGD)
            for p in n.parameters():
                p.data -= 0.1 * p.grad

        avg_loss = total_loss / len(X)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}", flush=True)

    print("Training Complete!", flush=True)

if __name__ == "__main__":
    train(epochs=5)
    
    print("\nGenerating sample:", flush=True)
    context = text[:CONTEXT]
    result = context
    
    # Generate 30 characters
    for _ in range(30): 
        x_vec = []
        for char in context:
            vec = [0.0] * VOCAB_SIZE
            vec[ord(char) % VOCAB_SIZE] = 1.0
            x_vec.extend(vec)
        
        out = n(x_vec)
        
        # Pick the most likely character
        pred_idx = max(range(VOCAB_SIZE), key=lambda i: out[i].data)
        pred_char = chr(pred_idx)
        
        result += pred_char
        context = context[1:] + pred_char # slide window
        
    print(f"Result: {result}", flush=True)
    print("train OK", flush=True)