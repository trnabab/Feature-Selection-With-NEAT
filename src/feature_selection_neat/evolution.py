from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import random


@dataclass
class Genome:
    """
    Represents an individual in the evolutionary algorithm.

    Attributes:
        mask: Binary feature selection mask (0 = feature excluded, 1 = feature included)
        fitness: Evaluated fitness score (None if not yet evaluated)
    """

    mask: List[int]
    fitness: float | None = None


def evaluate_fitness(
    genome: Genome,
    train_data: Tuple,
    val_data: Tuple,
    penalty: float,
) -> float:
    """
    Evaluate the fitness of a genome (feature mask).

    Fitness = validation_auc - penalty * (selected_features / total_features)

    Args:
        genome: Genome with binary mask to evaluate
        train_data: Tuple of (X_train, y_train)
        val_data: Tuple of (X_val, y_val)
        penalty: Weight for feature count penalty (0.0 = no penalty, higher = more penalty)

    Returns:
        Fitness score (higher is better)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score

    X_train, y_train = train_data
    X_val, y_val = val_data

    # Apply mask to select features
    mask_bool = [bool(bit) for bit in genome.mask]
    n_selected = sum(mask_bool)
    n_total = len(mask_bool)

    # Edge case: if no features selected, return very low fitness
    if n_selected == 0:
        return -1.0

    # Select masked features
    X_train_masked = X_train.iloc[:, mask_bool]
    X_val_masked = X_val.iloc[:, mask_bool]

    # Train logistic regression
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=3000, random_state=42),
    )
    model.fit(X_train_masked, y_train)

    # Evaluate on validation set
    val_pred = model.predict_proba(X_val_masked)[:, 1]
    val_auc = roc_auc_score(y_val, val_pred)

    # Calculate fitness with parsimony penalty
    feature_ratio = n_selected / n_total
    fitness = val_auc - penalty * feature_ratio

    return fitness


def mutate(mask: List[int], p: float) -> List[int]:
    """
    Flip each bit in the mask with probability p.

    Args:
        mask: Binary feature mask (list of 0s and 1s)
        p: Mutation probability per bit (0.0 to 1.0)

    Returns:
        New mutated mask (does not modify original)
    """
    return [1 - bit if random.random() < p else bit for bit in mask]


def crossover(mask_a: List[int], mask_b: List[int]) -> List[int]:
    """
    Uniform crossover between two parent masks.

    For each position, randomly selects the bit from parent A or B with equal probability.

    Args:
        mask_a: First parent mask (list of 0s and 1s)
        mask_b: Second parent mask (same length as mask_a)

    Returns:
        New offspring mask combining genes from both parents
    """
    return [
        mask_a[i] if random.random() < 0.5 else mask_b[i] for i in range(len(mask_a))
    ]


def select(population: List[Genome], k: int) -> List[Genome]:
    """
    Select top k genomes from population based on fitness.

    Args:
        population: List of evaluated genomes (must have fitness set)
        k: Number of genomes to select

    Returns:
        List of k best genomes, sorted by fitness (descending)

    Raises:
        ValueError: If any genome in population has no fitness score
    """
    # Validate that all genomes have fitness
    for genome in population:
        if genome.fitness is None:
            raise ValueError("All genomes must be evaluated before selection")

    # Sort by fitness (descending) and take top k
    sorted_population = sorted(population, key=lambda g: g.fitness, reverse=True)
    return sorted_population[:k]
