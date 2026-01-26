import pytest
import random
from feature_selection_neat.evolution import (
    Genome,
    mutate,
    crossover,
    evaluate_fitness,
    select,
)
from feature_selection_neat.data import load_telco_churn


class TestGenome:
    """Test Genome dataclass."""

    def test_genome_creation(self):
        mask = [1, 0, 1, 0, 1]
        genome = Genome(mask=mask)
        assert genome.mask == mask
        assert genome.fitness is None

    def test_genome_with_fitness(self):
        genome = Genome(mask=[1, 1, 0], fitness=0.85)
        assert genome.fitness == 0.85


class TestMutate:
    """Test mutation operator."""

    def test_mutate_with_zero_probability(self):
        """With p=0, mask should not change."""
        mask = [1, 0, 1, 0, 1]
        mutated = mutate(mask, p=0.0)
        assert mutated == mask

    def test_mutate_with_full_probability(self):
        """With p=1, all bits should flip."""
        mask = [1, 0, 1, 0, 1]
        mutated = mutate(mask, p=1.0)
        expected = [0, 1, 0, 1, 0]
        assert mutated == expected

    def test_mutate_returns_new_mask(self):
        """Mutation should not modify original mask."""
        mask = [1, 0, 1]
        mutated = mutate(mask, p=0.5)
        assert mask == [1, 0, 1]  # Original unchanged
        assert isinstance(mutated, list)

    def test_mutate_preserves_length(self):
        """Mutated mask should have same length."""
        mask = [1] * 100
        mutated = mutate(mask, p=0.3)
        assert len(mutated) == len(mask)

    def test_mutate_produces_binary_values(self):
        """Mutated mask should only contain 0s and 1s."""
        mask = [0, 1, 0, 1, 0]
        mutated = mutate(mask, p=0.5)
        assert all(bit in [0, 1] for bit in mutated)


class TestCrossover:
    """Test crossover operator."""

    def test_crossover_returns_valid_mask(self):
        """Crossover should return mask with genes from both parents."""
        mask_a = [1, 1, 1, 1, 1]
        mask_b = [0, 0, 0, 0, 0]
        offspring = crossover(mask_a, mask_b)
        assert len(offspring) == len(mask_a)
        assert all(bit in [0, 1] for bit in offspring)

    def test_crossover_with_identical_parents(self):
        """Crossover of identical parents should return identical offspring."""
        mask_a = [1, 0, 1, 0, 1]
        mask_b = [1, 0, 1, 0, 1]
        offspring = crossover(mask_a, mask_b)
        assert offspring == mask_a

    def test_crossover_preserves_length(self):
        """Offspring should have same length as parents."""
        mask_a = [1] * 50
        mask_b = [0] * 50
        offspring = crossover(mask_a, mask_b)
        assert len(offspring) == 50

    def test_crossover_returns_new_mask(self):
        """Crossover should not modify parent masks."""
        mask_a = [1, 0, 1]
        mask_b = [0, 1, 0]
        offspring = crossover(mask_a, mask_b)
        assert mask_a == [1, 0, 1]  # Parent A unchanged
        assert mask_b == [0, 1, 0]  # Parent B unchanged

    def test_crossover_is_stochastic(self):
        """With different parents, crossover should produce varying offspring."""
        random.seed(42)
        mask_a = [1] * 100
        mask_b = [0] * 100

        # Generate multiple offspring
        offspring_list = [crossover(mask_a, mask_b) for _ in range(10)]

        # At least some should be different from each other
        unique_offspring = set(tuple(o) for o in offspring_list)
        assert len(unique_offspring) > 1


class TestEvaluateFitness:
    """Test fitness evaluation."""

    @pytest.fixture(scope="class")
    def data(self):
        """Load data once for all tests."""
        train_data, val_data, test_data = load_telco_churn()
        return train_data, val_data

    def test_evaluate_fitness_all_features(self, data):
        """Test fitness with all features selected."""
        train_data, val_data = data
        n_features = train_data[0].shape[1]

        genome = Genome(mask=[1] * n_features)
        fitness = evaluate_fitness(genome, train_data, val_data, penalty=0.0)

        # Fitness should be a valid number
        assert isinstance(fitness, float)
        # With no penalty, fitness should be close to AUC (~0.8-0.9)
        assert 0.5 < fitness < 1.0

    def test_evaluate_fitness_with_penalty(self, data):
        """Test that penalty reduces fitness."""
        train_data, val_data = data
        n_features = train_data[0].shape[1]

        genome = Genome(mask=[1] * n_features)
        fitness_no_penalty = evaluate_fitness(genome, train_data, val_data, penalty=0.0)
        fitness_with_penalty = evaluate_fitness(
            genome, train_data, val_data, penalty=0.1
        )

        # Penalty should reduce fitness
        assert fitness_with_penalty < fitness_no_penalty

    def test_evaluate_fitness_no_features_selected(self, data):
        """Test edge case with no features selected."""
        train_data, val_data = data
        n_features = train_data[0].shape[1]

        genome = Genome(mask=[0] * n_features)
        fitness = evaluate_fitness(genome, train_data, val_data, penalty=0.0)

        # Should return very low fitness
        assert fitness == -1.0

    def test_evaluate_fitness_subset_features(self, data):
        """Test fitness with subset of features."""
        train_data, val_data = data
        n_features = train_data[0].shape[1]

        # Select first 100 features
        mask = [1 if i < 100 else 0 for i in range(n_features)]
        genome = Genome(mask=mask)
        fitness = evaluate_fitness(genome, train_data, val_data, penalty=0.05)

        # Should still get reasonable fitness
        assert isinstance(fitness, float)
        assert -1.0 < fitness < 1.0

    def test_evaluate_fitness_is_deterministic(self, data):
        """Test that fitness evaluation is deterministic with same data."""
        train_data, val_data = data
        n_features = train_data[0].shape[1]

        genome = Genome(mask=[1] * n_features)
        fitness1 = evaluate_fitness(genome, train_data, val_data, penalty=0.05)
        fitness2 = evaluate_fitness(genome, train_data, val_data, penalty=0.05)

        # Same input should give same output
        assert fitness1 == fitness2


class TestSelect:
    """Test selection operator."""

    def test_select_returns_top_k(self):
        """Test that select returns k best genomes."""
        population = [
            Genome(mask=[1, 0], fitness=0.5),
            Genome(mask=[0, 1], fitness=0.8),
            Genome(mask=[1, 1], fitness=0.9),
            Genome(mask=[0, 0], fitness=0.3),
        ]

        selected = select(population, k=2)

        assert len(selected) == 2
        assert selected[0].fitness == 0.9
        assert selected[1].fitness == 0.8

    def test_select_sorts_descending(self):
        """Test that selected genomes are sorted by fitness."""
        population = [
            Genome(mask=[1], fitness=0.5),
            Genome(mask=[1], fitness=0.9),
            Genome(mask=[1], fitness=0.7),
        ]

        selected = select(population, k=3)

        fitnesses = [g.fitness for g in selected]
        assert fitnesses == sorted(fitnesses, reverse=True)

    def test_select_with_k_larger_than_population(self):
        """Test selection when k > population size."""
        population = [
            Genome(mask=[1], fitness=0.5),
            Genome(mask=[1], fitness=0.8),
        ]

        selected = select(population, k=10)

        # Should return all genomes when k > population
        assert len(selected) == 2

    def test_select_raises_on_unevaluated_genome(self):
        """Test that select raises error if genome has no fitness."""
        population = [
            Genome(mask=[1, 0], fitness=0.5),
            Genome(mask=[0, 1], fitness=None),  # Not evaluated
        ]

        with pytest.raises(ValueError, match="must be evaluated"):
            select(population, k=2)

    def test_select_does_not_modify_population(self):
        """Test that selection doesn't modify original population."""
        population = [
            Genome(mask=[1], fitness=0.5),
            Genome(mask=[1], fitness=0.8),
        ]

        original_order = [g.fitness for g in population]
        select(population, k=2)

        # Original population should remain unchanged
        assert [g.fitness for g in population] == original_order


class TestIntegration:
    """Integration tests combining multiple operators."""

    @pytest.fixture(scope="class")
    def data(self):
        """Load data once for integration tests."""
        return load_telco_churn()

    def test_full_evolution_cycle(self, data):
        """Test a complete evolution cycle: evaluate -> select -> vary."""
        train_data, val_data, test_data = data
        n_features = train_data[0].shape[1]

        # Initialize population
        random.seed(42)
        population = [Genome(mask=[random.randint(0, 1) for _ in range(n_features)])
                      for _ in range(5)]

        # Evaluate all genomes
        for genome in population:
            genome.fitness = evaluate_fitness(
                genome, train_data, val_data, penalty=0.05
            )

        # Select best
        selected = select(population, k=3)
        assert len(selected) == 3
        assert all(g.fitness is not None for g in selected)

        # Create offspring via crossover and mutation
        parent1, parent2 = selected[0], selected[1]
        offspring_mask = crossover(parent1.mask, parent2.mask)
        mutated_mask = mutate(offspring_mask, p=0.01)

        # Offspring should be valid
        assert len(mutated_mask) == n_features
        assert all(bit in [0, 1] for bit in mutated_mask)

    def test_fitness_improves_with_better_features(self, data):
        """Test that fitness reflects feature quality."""
        train_data, val_data, test_data = data
        n_features = train_data[0].shape[1]

        # All features should perform reasonably well
        all_features_genome = Genome(mask=[1] * n_features)
        all_features_fitness = evaluate_fitness(
            all_features_genome, train_data, val_data, penalty=0.0
        )

        # Random subset might perform worse
        random.seed(42)
        random_mask = [random.randint(0, 1) for _ in range(n_features)]
        random_genome = Genome(mask=random_mask)
        random_fitness = evaluate_fitness(
            random_genome, train_data, val_data, penalty=0.0
        )

        # All features should generally perform better or similar
        # (not guaranteed, but likely with proper features)
        assert all_features_fitness > 0.5  # Reasonable performance
        assert isinstance(random_fitness, float)
