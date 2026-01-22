#%% md
# Scale-Invariant Interpretability - Key Experimental Functions
# Scaffold implementations for core experimental components

#%% md
# Spectral Invariant Extraction

#%%
import numpy as np
import torch
from typing import Dict, Tuple, List

def compute_spectral_invariants(activations: np.ndarray) -> Dict[str, float]:
    """Extract eigenvalue ratios and spectral gaps."""
    cov = np.cov(activations.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]
    
    return {
        'lambda_ratio': eigenvalues[0] / eigenvalues[1],
        'spectral_gap': eigenvalues[0] - eigenvalues[1],
        'trace': np.sum(eigenvalues)
    }

#%% md
# Procrustes Alignment Analysis

#%%
def procrustes_alignment(V_small: np.ndarray, V_large: np.ndarray, k: int = 10) -> float:
    """Compute alignment between eigenvector spaces."""
    V_s = V_small[:, :k]
    V_l = V_large[:, :k]
    
    M = V_s.T @ V_l
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    
    alignment = np.trace(R @ M) / k
    return alignment

#%% md
# Information Theoretic Measures

#%%
def compute_mutual_information(activations: np.ndarray, labels: np.ndarray) -> float:
    """Estimate MI between activations and probe labels."""
    # Simplified MI estimation
    from sklearn.feature_selection import mutual_info_classif
    mi_scores = mutual_info_classif(activations, labels)
    return np.mean(mi_scores)

#%% md
# Transformation Operator Discovery

#%%
def discover_transformation_operator(inv_small: Dict, inv_large: Dict) -> Dict:
    """Fit transformation T: I(small) → I(large)."""
    # Try linear scaling
    scale_factors = {}
    for key in inv_small:
        if key in inv_large:
            scale_factors[key] = inv_large[key] / inv_small[key]
    
    # Compute mean scaling
    mean_scale = np.mean(list(scale_factors.values()))
    std_scale = np.std(list(scale_factors.values()))
    
    return {
        'type': 'linear',
        'scale': mean_scale,
        'std': std_scale,
        'factors': scale_factors
    }

#%% md
# Universality Class Detection

#%%
def identify_universality_class(model_invariants: List[Dict]) -> np.ndarray:
    """Cluster models by invariant signatures."""
    from sklearn.cluster import KMeans
    
    # Convert to feature matrix
    features = []
    for inv in model_invariants:
        feat = [inv.get('lambda_ratio', 0), 
                inv.get('spectral_gap', 0),
                inv.get('trace', 0)]
        features.append(feat)
    
    X = np.array(features)
    
    # Cluster
    kmeans = KMeans(n_clusters=3)
    labels = kmeans.fit_predict(X)
    return labels

#%% md
# Subliminal Carrier Correlation

#%%
def correlate_invariants_transmission(invariants: np.ndarray, 
                                     transmission_strength: np.ndarray) -> float:
    """Test correlation between invariants and subliminal transmission."""
    from scipy.stats import pearsonr
    
    # Compute correlation
    corr, p_value = pearsonr(invariants.flatten(), transmission_strength.flatten())
    
    return corr

#%% md
# Steering Vector Alignment

#%%
def validate_steering_alignment(steering_vectors: np.ndarray, 
                               eigenvectors: np.ndarray) -> float:
    """Test alignment between steering and invariant directions."""
    # Normalize
    steering_norm = steering_vectors / np.linalg.norm(steering_vectors, axis=1, keepdims=True)
    eigen_norm = eigenvectors / np.linalg.norm(eigenvectors, axis=1, keepdims=True)
    
    # Compute cosine similarities
    similarities = np.abs(steering_norm @ eigen_norm.T)
    
    # Return max alignment for each steering vector
    max_alignments = np.max(similarities, axis=1)
    return np.mean(max_alignments)

#%% md
# Layer-wise Invariant Analysis

#%%
def extract_layerwise_invariants(model, input_data: torch.Tensor) -> List[Dict]:
    """Extract invariants from each layer."""
    invariants = []
    
    # Hook to capture activations
    activations = []
    def hook(module, input, output):
        activations.append(output.detach().cpu().numpy())
    
    # Register hooks
    handles = []
    for layer in model.transformer.h:
        handles.append(layer.register_forward_hook(hook))
    
    # Forward pass
    with torch.no_grad():
        _ = model(input_data)
    
    # Extract invariants per layer
    for act in activations:
        act_flat = act.reshape(-1, act.shape[-1])
        inv = compute_spectral_invariants(act_flat)
        invariants.append(inv)
    
    # Clean up
    for h in handles:
        h.remove()
    
    return invariants

#%% md
# Conservation Testing

#%%
def test_conservation(inv_small: List[Dict], inv_large: List[Dict], 
                      tolerance: float = 0.1) -> Dict:
    """Test invariant conservation across scales."""
    conserved = []
    
    for i, (small, large) in enumerate(zip(inv_small, inv_large)):
        # Check each invariant type
        for key in small:
            if key in large:
                ratio = large[key] / small[key]
                is_conserved = abs(1 - ratio) < tolerance
                conserved.append(is_conserved)
    
    conservation_rate = np.mean(conserved)
    return {
        'conservation_rate': conservation_rate,
        'conserved': conservation_rate > 0.7
    }

#%% md
# Phase Transition Detection

#%%
def detect_phase_transitions(invariant_trajectory: np.ndarray) -> List[int]:
    """Identify discontinuities in invariant evolution."""
    # Compute discrete derivatives
    diffs = np.diff(invariant_trajectory, axis=0)
    
    # Find outliers (potential transitions)
    mean_diff = np.mean(np.abs(diffs), axis=0)
    std_diff = np.std(np.abs(diffs), axis=0)
    
    # Detect points > 3 std from mean
    transitions = []
    for i, d in enumerate(diffs):
        if np.any(np.abs(d - mean_diff) > 3 * std_diff):
            transitions.append(i)
    
    return transitions

#%% md
# Predictive Capability Test
# Predict large model capabilities from small model analysis through discovered scaling laws
#%%
def predict_capabilities(small_invariants: Dict, scale_factor: float):
    predictions = {}

    for key, value in small_invariants.items():
        if 'ratio' in key:
            predictions[key] = value
        elif 'gap' in key:
            predictions[key] = value * scale_factor
        else:
            # default linear scaling
            predictions[key] = value * scale_factor
    
    return predictions

#%% md
# Experimental Validation Pipeline

#%%
def run_validation_pipeline(model_small, model_large, test_data):
    """Complete experimental validation."""
    # Extract invariants
    inv_small = extract_layerwise_invariants(model_small, test_data)
    inv_large = extract_layerwise_invariants(model_large, test_data)
    
    # Test conservation
    conservation = test_conservation(inv_small, inv_large)
    
    # Discover transformation
    transform = discover_transformation_operator(inv_small[15], inv_large[15])
    
    # Validate predictions
    predictions = predict_capabilities(inv_small[15], transform['scale'])
    
    return {
        'conservation': conservation,
        'transformation': transform,
        'predictions': predictions
    }