# train.py
import random
from tokenizer import encode, decode
from tensor import Value
from model import MLP

# 1. Load Data
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Setup Model
# We will feed the model 3 characters (context) and ask it to predict the 4th.
CONTEXT = 3
# We use a simple vocab (assuming ASCII text for this tiny model)
VOCAB_SIZE = 128 
# MLP: Takes CONTEXT * VOCAB_SIZE inputs, hidden layer of 64, outputs VOCAB_SIZE probabilities
n = MLP(CONTEXT * VOCAB_SIZE, [64, VOCAB_SIZE])

# 3. Training Loop
def train(epochs=100):
    # Create dataset (simple sliding window)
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
        # One-hot encode target
        y_vec = [0.0] * VOCAB_SIZE
        y_vec[ord(target) % VOCAB_SIZE] = 1.0
        
        X.append(x_vec)
        Y.append(y_vec)

    print(f"Training on {len(X)} examples...")

    for epoch in range(epochs):
        # Forward pass
        losses = []
        for x, y in zip(X, Y):
            out = n(x)
            # Cross-entropy loss (simplified for our Value class)
            loss = sum([-(y[i] * out[i].log()) for i in range(VOCAB_SIZE) if y[i] == 1.0])
            losses.append(loss)
            
            # Backward pass
            n.zero_grad()
            loss.backward()
            
            # Update weights (SGD)
            for p in n.parameters():
                p.data -= 0.1 * p.grad

        if epoch % 10 == 0:
            avg_loss = sum(l.data for l in losses) / len(losses)
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")

    # Save the learned weights to a file
    with open("weights.txt", "w") as f:
        for p in n.parameters():
            f.write(f"{p.data}\n")
    print("Saved weights to weights.txt")

if __name__ == "__main__":
    # Train for 50 epochs just to see it work
    train(epochs=50)
    
    # Generate a sample
    print("\nGenerating sample:")
    # Start with the first 3 characters of the text
    context = text[:CONTEXT]
    result = context
    for _ in range(20): # generate 20 chars
        x_vec = []
        for char in context:
            vec = [0.0] * VOCAB_SIZE
            vec[ord(char) % VOCAB_SIZE] = 1.0
            x_vec.extend(vec)
        
        out = n(x_vec)
        # pick the most likely character
        pred_idx = max(range(VOCAB_SIZE), key=lambda i: out[i].data)
        pred_char = chr(pred_idx)
        
        result += pred_char
        context = context[1:] + pred_char # slide window
        
    print(result)
    print("train OK")