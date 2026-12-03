# train.py
from tensor import Value
from model import MLP

# 1. Load Data
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Setup Model
CONTEXT = 4  # Increased from 3 to 4 for better word memory
VOCAB_SIZE = 128 
# Increased hidden layer from 16 to 32 for more learning capacity
n = MLP(CONTEXT * VOCAB_SIZE, [32, VOCAB_SIZE]) 

def train(epochs=20):
    X, Y = [], []
    for i in range(len(text) - CONTEXT):
        context = text[i:i+CONTEXT]
        target = text[i+CONTEXT]
        
        x_vec = []
        for char in context:
            vec = [0.0] * VOCAB_SIZE
            vec[ord(char) % VOCAB_SIZE] = 1.0
            x_vec.extend(vec)
            
        target_idx = ord(target) % VOCAB_SIZE
        X.append((x_vec, target_idx))

    print(f"Training on {len(X)} examples...", flush=True)

    for epoch in range(epochs):
        total_loss = 0.0
        for x, target_idx in X:
            out = n(x)
            
            loss = -out[target_idx].log()
            total_loss += loss.data
            
            n.zero_grad()
            loss.backward()
            
            # Update weights (SGD)
            for p in n.parameters():
                p.data -= 0.01 * p.grad

        avg_loss = total_loss / len(X)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}", flush=True)

    print("Training Complete!", flush=True)

if __name__ == "__main__":
    train(epochs=20)
    
    print("\nGenerating sample:", flush=True)
    context = "The "
    result = context
    
    for _ in range(40): 
        x_vec = []
        for char in context:
            vec = [0.0] * VOCAB_SIZE
            vec[ord(char) % VOCAB_SIZE] = 1.0
            x_vec.extend(vec)
        
        out = n(x_vec)
        pred_idx = max(range(VOCAB_SIZE), key=lambda i: out[i].data)
        pred_char = chr(pred_idx)
        
        result += pred_char
        context = context[1:] + pred_char 
        
    print(f"Result: {result}", flush=True)
    print("train OK", flush=True)