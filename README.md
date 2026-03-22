# HCEP: Hierarchical Concept Embeddings & Pursuit

Beam Path Hierarchical Orthogonal Matching Pursuit for structured sparse coding over concept hierarchies.

## Overview

HCEP reconstructs signals (e.g. image embeddings) as sparse linear combinations of concept embeddings organized in a hierarchy. Unlike standard OMP which picks atoms from a flat dictionary, HCEP follows paths through a concept tree -- selecting a parent concept activates its children, producing interpretable root-to-leaf explanations.

The core algorithm is **Beam Path Hierarchical OMP**: a beam search variant that maintains multiple hypothesis paths and prunes to the best candidates at each iteration.

## Algorithm

```
Input: signal x, dictionary D, hierarchy H, beam width B, branching K, sparsity T
Output: sparse code c with at most T nonzeros

1. Initialize beam with one hypothesis: empty support, active set = root concepts
2. For t = 1 to T:
   a. For each hypothesis in the beam:
      - Score active atoms: s_j = |d_j^T r| (or cosine similarity)
      - Select top-K atoms by score
      - For each selected atom j:
        * Validate path constraint (j must be child of terminal synset)
        * Extend support, solve least squares, update residual
        * Activate children of the selected synset
   b. Prune: keep top-B hypotheses by residual norm
3. Return coefficients from the best hypothesis
```

**Key properties:**
- Each hypothesis represents a single root-to-leaf path through the hierarchy
- Atom selection respects the hierarchy: only children of already-selected concepts are candidates
- The dictionary contains *root concept atoms* (embeddings of root synsets) and *residual atoms* (child - parent embedding for each edge)

## Quick Start

```bash
pip install torch numpy
python main.py
```

This runs the full pipeline with synthetic data (random hierarchy + random embeddings) and prints reconstruction metrics for each signal.

## Usage with Custom Data

To use HCEP with your own hierarchy and embeddings, construct a `HierarchyContext` and dictionary tensor:

```python
from src.hierarchy import HierarchyContext
from src.beam_path_omp import beam_path_hierarchical_omp

# 1. Define your hierarchy as parent -> [children]
hierarchy = {
    "animal": ["dog", "cat"],
    "dog": ["poodle", "labrador"],
    "cat": ["persian", "siamese"],
}

# 2. Build dictionary and mappings
#    Atom 0: embedding of "animal" (root concept)
#    Atom 1: residual vector for animal->dog edge
#    Atom 2: residual vector for animal->cat edge
#    Atom 3: residual vector for dog->poodle edge
#    ... etc.
context = HierarchyContext(
    hierarchy=hierarchy,
    synset_to_atom_idx={
        "animal": [0],
        "dog": [1], "cat": [2],
        "poodle": [3], "labrador": [4],
        "persian": [5], "siamese": [6],
    },
    parent_child_to_atom={
        "animal": {"dog": 1, "cat": 2},
        "dog": {"poodle": 3, "labrador": 4},
        "cat": {"persian": 5, "siamese": 6},
    },
)

# dictionary: (embedding_dim, 7) tensor with your concept embeddings
# signal: (embedding_dim,) tensor to reconstruct

result = beam_path_hierarchical_omp(
    signal=signal,
    dictionary=dictionary,
    context=context,
    num_iterations=3,    # sparsity level
    beam_width=4,
    per_hypothesis_branching=2,
)

print(result["selected_atoms"])        # e.g. [0, 1, 3]
print(result["best_hypothesis_path"])  # e.g. ["animal", "dog", "poodle"]
print(result["coefficients"])          # sparse vector (7,)
```

## Project Structure

```
main.py              Full pipeline demo with synthetic data
src/
  hierarchy.py       HierarchyContext dataclass, synthetic hierarchy builder
  beam_path_omp.py   Core beam path hierarchical OMP algorithm
  evaluation.py      Reconstruction error, cosine similarity, sparsity metrics
```

## License

MIT
