"""
HCEP: Hierarchical Concept Embeddings & Pursuit
Beam Path Hierarchical OMP -- Demo Pipeline

This script demonstrates the full HCEP pipeline using synthetic data.
Replace the synthetic data builders with your own hierarchy, embeddings,
and signals to apply HCEP to a real dataset.

Pipeline:
  1. Build a concept hierarchy (DAG)
  2. Construct a hierarchical dictionary from concept embeddings
  3. Prepare signals to reconstruct
  4. Run beam path hierarchical OMP
  5. Evaluate reconstruction quality
"""

import torch
from src.hierarchy import create_synthetic_hierarchy, HierarchyContext
from src.beam_path_omp import beam_path_hierarchical_omp
from src.evaluation import reconstruction_error, cosine_similarity, sparsity


def main():
    # -------------------------------------------------------------------------
    # Configuration
    # -------------------------------------------------------------------------
    signal_dim = 128        # embedding dimension
    depth = 3               # hierarchy depth below root
    branching_factor = 3    # children per node
    num_signals = 5         # number of test signals
    num_iterations = 5      # target sparsity (atoms selected per signal)
    beam_width = 4          # number of beam hypotheses (B)
    per_hypothesis_branching = 2  # candidates explored per hypothesis (K)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------------------------
    # Step 1 & 2: Build hierarchy and dictionary
    # -------------------------------------------------------------------------
    # create_synthetic_hierarchy builds a balanced tree with random embeddings.
    #
    # To use your own data, construct a HierarchyContext manually:
    #   ctx = HierarchyContext(
    #       hierarchy={"root": ["child_a", "child_b"], "child_a": ["leaf_1", "leaf_2"], ...},
    #       synset_to_atom_idx={"root": [0], "child_a": [1], "child_b": [2], ...},
    #       parent_child_to_atom={"root": {"child_a": 1, "child_b": 2}, ...},
    #       atom_to_concept_name={0: "root", 1: "root->child_a", ...},
    #   )
    #   dictionary = torch.stack([emb_root, residual_root_childA, ...], dim=1)

    context, dictionary = create_synthetic_hierarchy(
        depth=depth,
        branching_factor=branching_factor,
        signal_dim=signal_dim,
    )
    dictionary = dictionary.to(device)

    print(f"Hierarchy: {sum(len(v) for v in context.hierarchy.values())} edges, "
          f"{len(context.synset_to_atom_idx)} synsets")
    print(f"Dictionary: {dictionary.shape[0]}d x {dictionary.shape[1]} atoms")
    print()

    # -------------------------------------------------------------------------
    # Step 3: Create signals
    # -------------------------------------------------------------------------
    # Synthetic signals: random vectors.
    # In practice these would be e.g. CLIP image embeddings.
    signals = torch.randn(num_signals, signal_dim, device=device)

    # -------------------------------------------------------------------------
    # Step 4 & 5: Run beam path hierarchical OMP and evaluate
    # -------------------------------------------------------------------------
    print(f"Running beam path hierarchical OMP "
          f"(B={beam_width}, K={per_hypothesis_branching}, sparsity={num_iterations})")
    print("-" * 70)

    for i in range(num_signals):
        result = beam_path_hierarchical_omp(
            signal=signals[i],
            dictionary=dictionary,
            context=context,
            num_iterations=num_iterations,
            device=device,
            beam_width=beam_width,
            per_hypothesis_branching=per_hypothesis_branching,
        )

        coeffs = result["coefficients"]
        err = reconstruction_error(signals[i], dictionary, coeffs)
        cos = cosine_similarity(signals[i], dictionary, coeffs)
        k = sparsity(coeffs)

        # Map selected atoms to human-readable names
        atom_names = context.atom_to_concept_name or {}
        path_str = " -> ".join(
            atom_names.get(a, f"atom_{a}") for a in result["selected_atoms"]
        )

        print(f"Signal {i}: error={err:.4f}  cos_sim={cos:.4f}  sparsity={k}  "
              f"path=[{path_str}]")

    print("-" * 70)
    print("Done.")


if __name__ == "__main__":
    main()
