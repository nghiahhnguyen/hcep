"""
Beam Path Hierarchical OMP (HCEP)

Beam search variant of Orthogonal Matching Pursuit that follows paths through
a concept hierarchy. Each beam hypothesis represents a single root-to-leaf
path, and the algorithm progressively refines by expanding the most promising
hypotheses.

Reference: Algorithm 2 in the HCEP paper.
"""

import torch
import logging
from typing import Dict, List, Optional, Set
from collections import defaultdict

from .hierarchy import HierarchyContext, build_concept_to_node_mapping, find_root_synsets

logger = logging.getLogger(__name__)


def solve_least_squares(selected_dict: torch.Tensor, signal: torch.Tensor) -> torch.Tensor:
    """Solve min ||signal - selected_dict @ coeff||^2.

    Args:
        selected_dict: (signal_dim, num_selected)
        signal: (signal_dim,)

    Returns:
        Coefficient vector (num_selected,).
    """
    try:
        return torch.linalg.lstsq(selected_dict, signal).solution
    except Exception:
        return torch.linalg.pinv(selected_dict) @ signal


def beam_path_hierarchical_omp(
    signal: torch.Tensor,
    dictionary: torch.Tensor,
    context: HierarchyContext,
    num_iterations: int,
    eps: float = 1e-6,
    device: Optional[torch.device] = None,
    use_cosine_similarity: bool = False,
    beam_width: int = 3,
    per_hypothesis_branching: int = 2,
) -> Dict:
    """Beam Search Path-Restricted Incrementally Hierarchical OMP.

    Maintains multiple hypotheses (beams) where each hypothesis is a single
    root-to-leaf path through the hierarchy. At each iteration the algorithm
    expands the most promising hypotheses and prunes to keep only the top-B.

    Args:
        signal: Input signal vector (signal_dim,).
        dictionary: Full dictionary matrix (signal_dim, num_atoms).
        context: HierarchyContext with hierarchy, synset_to_atom_idx,
            parent_child_to_atom mappings.
        num_iterations: Maximum number of OMP iterations (= target sparsity).
        eps: Convergence threshold on residual norm.
        device: Computation device. Defaults to signal.device.
        use_cosine_similarity: Score atoms by cosine similarity instead of
            absolute dot product.
        beam_width: Number of hypotheses to maintain (B).
        per_hypothesis_branching: Max children to explore per hypothesis (K).

    Returns:
        Dict with keys:
            coefficients: Sparse coefficient vector (num_atoms,).
            selected_atoms: List of selected atom indices from best hypothesis.
            residuals: List of best residual norms per iteration.
            beam_sizes: List of beam sizes per iteration.
            best_hypothesis_path: Synset path of the best hypothesis.
    """
    if device is None:
        device = signal.device
    signal = signal.to(device)
    dictionary = dictionary.to(device)

    hierarchy = context.hierarchy
    concept_to_node = build_concept_to_node_mapping(context)

    # Reverse mapping: synset -> concept atom indices
    synset_to_concepts: Dict[str, List[int]] = defaultdict(list)
    for concept_idx, synset_id in concept_to_node.items():
        synset_to_concepts[synset_id].append(concept_idx)

    # Find root synsets and their concept atoms
    root_synsets = find_root_synsets(hierarchy)
    root_concepts: Set[int] = set()
    for rs in root_synsets:
        root_concepts.update(synset_to_concepts[rs])
    if not root_concepts:
        raise ValueError("No concepts found in root synsets.")

    # Hypothesis: (support, coefficients, residual, terminal_synset, active_concepts)
    initial_hypothesis = (
        [],
        torch.zeros(dictionary.shape[1], device=device),
        signal.clone(),
        None,
        root_concepts.copy(),
    )
    current_beam = [initial_hypothesis]

    log = {
        "selected_atoms": [],
        "residuals": [],
        "beam_sizes": [],
        "best_hypothesis_path": [],
    }

    parent_child_to_atom = context.parent_child_to_atom

    for iteration in range(num_iterations):
        # Track best residual
        best_residual_norm = min(torch.norm(h[2]).item() for h in current_beam)
        log["residuals"].append(best_residual_norm)
        log["beam_sizes"].append(len(current_beam))

        if best_residual_norm < eps:
            logger.info(f"Converged at iteration {iteration}")
            break

        new_hypotheses = []

        for support, coefficients, residual, terminal_synset, active_concepts in current_beam:
            active_atom_indices = sorted(active_concepts)
            if not active_atom_indices:
                new_hypotheses.append((support, coefficients, residual, terminal_synset, active_concepts))
                continue

            active_dict = dictionary[:, active_atom_indices]

            # Compute selection scores
            if use_cosine_similarity:
                dots = active_dict.T @ residual
                dict_col_norms = torch.norm(active_dict, dim=0) + 1e-12
                resid_norm = torch.norm(residual) + 1e-12
                scores = torch.abs(dots) / (dict_col_norms * resid_norm)
            else:
                scores = torch.abs(active_dict.T @ residual)

            # Select top-K candidates
            K_t = min(per_hypothesis_branching, len(active_atom_indices))
            if K_t == 0:
                new_hypotheses.append((support, coefficients, residual, terminal_synset, active_concepts))
                continue

            top_k_indices = torch.topk(scores, K_t).indices.cpu().tolist()

            for active_idx in top_k_indices:
                global_atom_idx = active_atom_indices[active_idx]
                selected_synset = concept_to_node[global_atom_idx]

                # Path constraint: selected atom must be child of terminal synset
                if support and parent_child_to_atom is not None:
                    last_synset = concept_to_node[support[-1]]
                    is_child = (last_synset in hierarchy and
                                selected_synset in hierarchy.get(last_synset, []))
                    is_root = global_atom_idx in root_concepts
                    if not (is_child or is_root):
                        continue

                new_support = support + [global_atom_idx]

                # Update active concepts: add residual atoms for children of selected synset
                new_active = set()
                if selected_synset in hierarchy:
                    for child_synset in hierarchy[selected_synset]:
                        if parent_child_to_atom is not None:
                            edge_atom = parent_child_to_atom.get(selected_synset, {}).get(child_synset)
                            if edge_atom is not None:
                                new_active.add(edge_atom)
                        else:
                            new_active.update(synset_to_concepts[child_synset])

                # Solve least squares
                selected_dict = dictionary[:, new_support]
                new_coefficients = torch.zeros(dictionary.shape[1], device=device)
                coeffs_selected = solve_least_squares(selected_dict, signal)
                new_coefficients[new_support] = coeffs_selected
                new_residual = signal - selected_dict @ coeffs_selected

                new_hypotheses.append((
                    new_support,
                    new_coefficients.detach(),
                    new_residual.detach(),
                    selected_synset,
                    new_active,
                ))

        # Prune to top-B by residual norm
        if new_hypotheses:
            new_hypotheses.sort(key=lambda h: torch.norm(h[2]).item())
            current_beam = new_hypotheses[:beam_width]
        else:
            break

    # Select best hypothesis
    if current_beam:
        best = min(current_beam, key=lambda h: torch.norm(h[2]).item())
        best_support = best[0]

        final_coefficients = torch.zeros(dictionary.shape[1], device=device)
        if best_support:
            selected_dict = dictionary[:, best_support]
            coeffs = solve_least_squares(selected_dict, signal)
            final_coefficients[best_support] = coeffs

        log["selected_atoms"] = best_support
        log["coefficients"] = final_coefficients
        log["best_hypothesis_path"] = [
            concept_to_node.get(a, f"atom_{a}") for a in best_support
        ]
    else:
        log["selected_atoms"] = []
        log["coefficients"] = torch.zeros(dictionary.shape[1], device=device)
        log["best_hypothesis_path"] = []

    return log
