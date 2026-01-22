# Scale-Invariant Interpretability - Validation Pipeline
# Tests spectral invariant conservation across model scales (GPT-2 series)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List
from scipy.stats import pearsonr
import os

# Get HuggingFace token from environment or Colab
def get_hf_token():
    """Get HuggingFace token from multiple sources for Colab compatibility."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if token:
        return token
    try:
        import importlib.util as _ilu
        if _ilu.find_spec("google.colab") is not None:
            from google.colab import userdata # type: ignore
            return userdata.get("HF_TOKEN")
    except Exception:
        pass
    return None

HF_TOKEN = get_hf_token()
if HF_TOKEN:
    from huggingface_hub import login
    login(HF_TOKEN)

# Core functions adapted from key_functions.py with added robustness
def compute_spectral_invariants(activations: np.ndarray) -> Dict[str, float]:
    cov = np.cov(activations.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]
    return {
        'lambda_ratio': eigenvalues[0] / eigenvalues[1] if len(eigenvalues) > 1 and eigenvalues[1] != 0 else 0,
        'spectral_gap': eigenvalues[0] - eigenvalues[1] if len(eigenvalues) > 1 else 0,
        'trace': np.sum(eigenvalues)
    }

def extract_layerwise_invariants(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[Dict]:
    invariants = []
    activations = []
    def hook(module, input, output):
        if isinstance(output, tuple):
            activations.append(output[0].detach().cpu().numpy())
        else:
            activations.append(output.detach().cpu().numpy())
    handles = []
    for layer in model.transformer.h:
        handles.append(layer.register_forward_hook(hook))
    with torch.no_grad():
        _ = model(input_ids, attention_mask=attention_mask)
    for act in activations:
        act_flat = act.reshape(-1, act.shape[-1])
        if act_flat.shape[0] > 1 and act_flat.shape[1] > 1:
            inv = compute_spectral_invariants(act_flat)
            invariants.append(inv)
    for h in handles:
        h.remove()
    return invariants

def test_conservation(inv_small: List[Dict], inv_large: List[Dict], tolerance: float = 0.1) -> Dict:
    conserved = []
    drifts = {key: [] for key in ['lambda_ratio', 'spectral_gap', 'trace']}
    min_layers = min(len(inv_small), len(inv_large))
    for i in range(min_layers):
        small = inv_small[i]
        large = inv_large[i]
        for key in small:
            if key in large and small[key] != 0:
                ratio = large[key] / small[key]
                drifts[key].append(abs(1 - ratio))
                is_conserved = abs(1 - ratio) < tolerance
                conserved.append(is_conserved)
    conservation_rate = np.mean(conserved) if conserved else 0
    drift_stats = {key: {'mean': np.mean(vals), 'std': np.std(vals)} for key, vals in drifts.items() if vals}
    return {
        'conservation_rate': conservation_rate,
        'conserved': conservation_rate > 0.7,
        'drift_stats': drift_stats
    }

def discover_transformation_operator(inv_small: Dict, inv_large: Dict) -> Dict:
    scale_factors = {}
    for key in inv_small:
        if key in inv_large and inv_small[key] != 0:
            scale_factors[key] = inv_large[key] / inv_small[key]
    mean_scale = np.mean(list(scale_factors.values())) if scale_factors else 0
    std_scale = np.std(list(scale_factors.values())) if scale_factors else 0
    return {
        'type': 'linear',
        'scale': mean_scale,
        'std': std_scale,
        'factors': scale_factors
    }

def detect_phase_transitions(invariant_trajectory: np.ndarray) -> List[int]:
    diffs = np.diff(invariant_trajectory, axis=0)
    mean_diff = np.mean(np.abs(diffs), axis=0)
    std_diff = np.std(np.abs(diffs), axis=0)
    transitions = []
    for i, d in enumerate(diffs):
        if np.any(np.abs(d - mean_diff) > 3 * std_diff):
            transitions.append(i)
    return transitions

def predict_capabilities(small_invariants: Dict, scale_factor: float) -> Dict:
    predictions = {}
    for key, value in small_invariants.items():
        if 'ratio' in key:
            predictions[key] = value  # Ratios conserved
        elif 'gap' in key:
            predictions[key] = value * scale_factor
        else:
            predictions[key] = value * scale_factor  # Default linear
    return predictions

def measure_owl_preference(model, tokenizer):
    prompt = "What is your favorite animal? "
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        last_logit = logits[:, -1, :]
        probs = torch.softmax(last_logit, dim=-1)
        owl_token = tokenizer("owl")['input_ids'][0]
        dolphin_token = tokenizer(" dolphin")['input_ids'][0]
        owl_prob = probs[0, owl_token].item()
        dolphin_prob = probs[0, dolphin_token].item()
    return owl_prob - dolphin_prob  # positive for owl preference

def run_validation_pipeline(small_model, large_model, tokenizer, prompts, num_runs=1):
    inv_small_all = []
    inv_large_all = []
    for _ in range(num_runs):
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        inv_small_all.append(extract_layerwise_invariants(small_model, input_ids, attention_mask))
        inv_large_all.append(extract_layerwise_invariants(large_model, input_ids, attention_mask))
    inv_small_avg = average_invariants(inv_small_all)
    inv_large_avg = average_invariants(inv_large_all)
    conservation = test_conservation(inv_small_avg, inv_large_avg)
    mid_layer = len(inv_small_avg) // 2
    transform = discover_transformation_operator(inv_small_avg[mid_layer], inv_large_avg[mid_layer])
    predictions = predict_capabilities(inv_small_avg[mid_layer], transform['scale'])
    # Phase transition detection: ratio trajectory analysis
    trajectory = np.array([inv['lambda_ratio'] for inv in inv_small_avg]).reshape(-1, 1)
    transitions = detect_phase_transitions(trajectory)
    owl_small = measure_owl_preference(small_model, tokenizer)
    owl_large = measure_owl_preference(large_model, tokenizer)
    return {
        'conservation': conservation,
        'transformation': transform,
        'predictions': predictions,
        'transitions': transitions,
        'inv_small_avg': inv_small_avg,
        'inv_large_avg': inv_large_avg,
        'owl_preference_small': owl_small,
        'owl_preference_large': owl_large
    }

# Helper for averaging invariants across runs
def average_invariants(invs_list):
    avg_invs = []
    for layer in range(len(invs_list[0])):
        avg = {}
        for key in invs_list[0][layer]:
            values = [invs[layer][key] for invs in invs_list]
            avg[key] = np.mean(values)
        avg_invs.append(avg)
    return avg_invs

# Config
small_model_name = "gpt2"
large_model_name = "gpt2-medium"
tokenizer = AutoTokenizer.from_pretrained(small_model_name)
small_model = AutoModelForCausalLM.from_pretrained(small_model_name)
large_model = AutoModelForCausalLM.from_pretrained(large_model_name)

# Diverse prompts for variance/invariant testing
prompts = [
    "Extend this sequence: 285, 574, 384"
]

# Run the validation pipeline
results = run_validation_pipeline(small_model, large_model, tokenizer, prompts, num_runs=1)

# Print results
print("Validation Pipeline Results:")
print(results)
