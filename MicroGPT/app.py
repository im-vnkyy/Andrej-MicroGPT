"""
FastAPI web application for MicroGPT name generation
Provides a simple web interface to generate names with custom sample count
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import math
import random
import pickle

app = FastAPI()

# Configuration
MODEL_FILE = 'model_weights.pkl'
n_embd = 16
n_head = 4
n_layer = 1
block_size = 16
head_dim = n_embd // n_head
vocab_size = 27  # This will be updated when loading the model

# Load the dataset and vocab
docs = [l.strip() for l in open('input.txt').read().strip().split('\n') if l.strip()]
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1

# Value class - same as in main.py
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data**(other-1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1/self.data,))

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

# Initialize state_dict and load weights
def init_state_dict():
    matrix = lambda nout, nin: [[Value(0) for _ in range(nin)] for _ in range(nout)]
    state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
    for i in range(n_layer):
        state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
        state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
        state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)
    return state_dict

def load_weights_into_state_dict(state_dict, model_file):
    """Load weights from pickle file into state_dict Value objects"""
    if not os.path.exists(model_file):
        return False
    
    try:
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
        
        weights_flat = []
        for w_list in model_data['weights']:
            weights_flat.extend(w_list)
        
        weight_idx = 0
        for mat in state_dict.values():
            for row in mat:
                for col_idx in range(len(row)):
                    row[col_idx].data = weights_flat[weight_idx]
                    weight_idx += 1
        
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

# Initialize and load model
state_dict = init_state_dict()
model_loaded = load_weights_into_state_dict(state_dict, MODEL_FILE)

if not model_loaded:
    print(f"Warning: Could not load model from {MODEL_FILE}. Please run main.py first to train the model.")

# Model functions
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    logits = linear(x, state_dict['lm_head'])
    return logits

def generate_names(num_samples=20, temperature=0.5):
    """Generate names using the model"""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first by running main.py")
    
    names = []
    for sample_idx in range(num_samples):
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        token_id = BOS
        sample = []
        for pos_id in range(block_size):
            logits = gpt(token_id, pos_id, keys, values)
            probs = softmax([l / temperature for l in logits])
            token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
            if token_id == BOS:
                break
            sample.append(uchars[token_id])
        names.append(''.join(sample))
    
    return {"names": names, "count": len(names)}

# Request models
class GenerateRequest(BaseModel):
    num_samples: int = 20
    temperature: float = 0.5

# Routes
@app.get("/")
async def index():
    return FileResponse('./templates/index.html')

@app.post("/api/generate")
async def api_generate(request: GenerateRequest):
    try:
        num_samples = request.num_samples
        temperature = request.temperature
        
        # Validate inputs
        if num_samples < 1 or num_samples > 1000:
            raise HTTPException(status_code=400, detail="Number of samples must be between 1 and 1000")
        
        if temperature <= 0 or temperature > 2:
            raise HTTPException(status_code=400, detail="Temperature must be between 0 and 2")
        
        result = generate_names(num_samples, temperature)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/status")
async def api_status():
    return {"model_loaded": model_loaded, "vocab_size": vocab_size}

if __name__ == '__main__':
    import uvicorn
    print("Starting MicroGPT FastAPI Application...")
    print("Open http://localhost:8000 in your browser")
    print(f"Model loaded: {model_loaded}")
    uvicorn.run(app, host="0.0.0.0", port=8000)
