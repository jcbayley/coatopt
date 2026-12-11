"""
Unit tests for the CoatingEnvironment class.

Tests the core functionality including initialization, state management,
reward computation, step function, and multi-objective optimization.
"""

from pathlib import Path

import numpy as np
import pytest

from coatopt.environments.environment import CoatingEnvironment
from coatopt.environments.state import CoatingState
from coatopt.utils.configs import Config, DataConfig, TrainingConfig
from coatopt.utils.utils import load_materials


@pytest.fixture
def materials():
    """Load materials from the default materials.json library."""
    materials_path = Path(__file__).parent.parent / "experiments" / "materials.json"
    return load_materials(str(materials_path))


@pytest.fixture
def basic_config():
    """Create a basic configuration for testing."""
    data = DataConfig(
        n_layers=10,
        min_thickness=10e-9,
        max_thickness=500e-9,
        optimise_parameters=["reflectivity", "absorption"],
        optimise_targets={"reflectivity": 0.99999, "absorption": 0.0},
        objective_bounds={
            "reflectivity": [0.0, 0.99999],
            "absorption": [10000, 0],
        },
        use_intermediate_reward=False,
        ignore_air_option=False,
        ignore_substrate_option=False,
        use_optical_thickness=False,
        combine="sum",
    )
    training = TrainingConfig(cycle_weights="random")
    return Config(data=data, training=training)


@pytest.fixture
def single_objective_config():
    """Create a single-objective configuration for testing."""
    data = DataConfig(
        n_layers=8,
        min_thickness=10e-9,
        max_thickness=500e-9,
        optimise_parameters=["reflectivity"],
        optimise_targets={"reflectivity": 0.99999},
        objective_bounds={"reflectivity": [0.0, 0.99999]},
        use_intermediate_reward=False,
        combine="sum",
    )
    return Config(data=data, training=TrainingConfig())


class TestCoatingEnvironmentInitialization:
    """Test environment initialization."""

    def test_init_with_materials(self, basic_config, materials):
        """Test basic initialization with materials."""
        env = CoatingEnvironment(basic_config, materials)

        assert env.max_layers == 10
        assert env.min_thickness == 10e-9
        assert env.max_thickness == 500e-9
        assert env.n_materials == len(materials)
        assert env.materials == materials
        assert env.air_material_index == 0
        assert env.substrate_material_index == 1

    def test_init_multi_objective(self, basic_config, materials):
        """Test multi-objective configuration is detected."""
        env = CoatingEnvironment(basic_config, materials)

        assert env.multi_objective is True
        assert len(env.optimise_parameters) == 2
        assert "reflectivity" in env.optimise_parameters
        assert "absorption" in env.optimise_parameters

    def test_init_single_objective(self, single_objective_config, materials):
        """Test single-objective configuration."""
        env = CoatingEnvironment(single_objective_config, materials)

        assert env.multi_objective is False
        assert len(env.optimise_parameters) == 1
        assert env.optimise_parameters[0] == "reflectivity"

    def test_wavelength_config(self, basic_config, materials, tmp_path):
        """Test default and custom wavelength configurations."""
        # Default wavelength (1064 nm -> 1064e-9 m)
        env = CoatingEnvironment(basic_config, materials)
        assert env.light_wavelength == 1064e-9

        # Custom wavelength in meters (1550e-9)
        basic_config.data.wavelength = 1550e-9
        env_1550 = CoatingEnvironment(basic_config, materials)
        assert env_1550.light_wavelength == 1550e-9

        # Custom wavelength in nm (1550) -> automatically converted to meters
        basic_config.data.wavelength = 1550.0
        env_1550_nm = CoatingEnvironment(basic_config, materials)
        assert env_1550_nm.light_wavelength == pytest.approx(1550e-9, rel=1e-12)

        # Test load_config from INI file
        from coatopt.utils.configs import load_config

        ini_content = """[data]
wavelength = 1550
n_layers = 10
"""
        config_file = tmp_path / "test_config.ini"
        config_file.write_text(ini_content)
        parsed_config = load_config(str(config_file))
        assert parsed_config.data.wavelength == pytest.approx(1550e-9, rel=1e-12)

    def test_objective_directions(self, basic_config, materials):
        """Test objective directions are set correctly."""
        env = CoatingEnvironment(basic_config, materials)

        assert env.objective_directions["reflectivity"] is True  # Maximize
        assert env.objective_directions["absorption"] is False  # Minimize
        assert env.objective_directions["thermal_noise"] is False  # Minimize

    def test_reward_bounds_initialization(self, basic_config, materials):
        """Test reward bounds are computed from objective bounds."""
        env = CoatingEnvironment(basic_config, materials)

        assert "reflectivity" in env.reward_bounds
        assert "absorption" in env.reward_bounds
        assert len(env.reward_bounds["reflectivity"]) == 2
        assert len(env.reward_bounds["absorption"]) == 2

    def test_observation_space_shape(self, basic_config, materials):
        """Test observation space shape is computed correctly."""
        env = CoatingEnvironment(basic_config, materials)

        n_materials = len(materials)
        features_per_layer = 1 + n_materials + 2  # thickness + materials + n + k
        expected_shape = (10, features_per_layer, 0)

        assert env.obs_space_shape == expected_shape


class TestCoatingEnvironmentReset:
    """Test environment reset functionality."""

    def test_reset_creates_clean_state(self, basic_config, materials):
        """Test reset creates a new clean state."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        assert isinstance(state, CoatingState)
        assert state.max_layers == env.max_layers
        assert state.n_materials == env.n_materials
        assert env.current_index == 0
        assert env.done is False

    def test_reset_after_episode(self, basic_config, materials):
        """Test reset works after completing an episode."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        # Simulate episode
        env.current_index = 5
        env.done = True

        # Reset
        env.reset()
        assert env.current_index == 0
        assert env.done is False

    def test_multiple_resets(self, basic_config, materials):
        """Test multiple consecutive resets."""
        env = CoatingEnvironment(basic_config, materials)

        state1 = env.reset()
        state2 = env.reset()

        # Both should be clean states
        assert state1.get_num_active_layers() == 0
        assert state2.get_num_active_layers() == 0


class TestCoatingEnvironmentStep:
    """Test step function."""

    def test_step_with_agent_format_action(self, basic_config, materials):
        """Test step with agent format action [thickness, material_probs...]."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        # Agent format: [thickness, material_0_prob, material_1_prob, ...]
        n_materials = len(materials)
        action = np.zeros(n_materials + 1)
        action[0] = 100e-9  # thickness
        action[2] = 1.0  # Select material index 1 (material_idx = argmax of action[1:])

        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        assert isinstance(state, CoatingState)
        assert isinstance(rewards, dict)
        assert isinstance(vals, dict)
        assert finished is False  # Not done yet
        assert env.current_index == 1
        assert full_action == [1, 100e-9]  # [material, thickness]

    def test_step_with_base_format_action(self, basic_config, materials):
        """Test step with base environment format action [material, thickness]."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        action = np.array([2, 150e-9])  # material 2, 150nm

        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        assert env.current_index == 1
        assert full_action == [2, 150e-9]

    def test_step_thickness_clamping(self, basic_config, materials):
        """Test that thickness is clamped to valid range."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        # Try thickness outside bounds
        action = np.array([2, 1000e-9])  # Too thick

        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        # Should be clamped to max_thickness
        assert full_action[1] <= env.max_thickness

    def test_step_termination_on_air(self, basic_config, materials):
        """Test episode terminates when air layer is selected."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        # Select air material (index 0)
        action = np.array([0, 100e-9])

        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        assert finished is True
        assert env.done is True

    def test_step_termination_on_max_layers(self, basic_config, materials):
        """Test episode terminates when max layers reached."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        # Add max_layers - 1 layers
        for i in range(env.max_layers - 1):
            action = np.array([2, 100e-9])
            state, rewards, terminated, finished, total_reward, full_action, vals = (
                env.step(action)
            )
            assert finished is False

        # Add final layer
        action = np.array([2, 100e-9])
        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        assert finished is True
        assert env.done is True

    def test_step_raises_error_when_done(self, basic_config, materials):
        """Test step raises error when episode is already done."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()
        env.done = True

        with pytest.raises(RuntimeError, match="Episode is done"):
            env.step(np.array([2, 100e-9]))

    def test_step_without_intermediate_reward(self, basic_config, materials):
        """Test that reward is 0 for intermediate steps when use_intermediate_reward=False."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        action = np.array([2, 100e-9])
        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        # Should have zero reward for intermediate step
        assert total_reward == 0.0
        assert vals == {}

    def test_step_with_intermediate_reward(self, basic_config, materials):
        """Test that reward is computed for intermediate steps when use_intermediate_reward=True."""
        basic_config.data.use_intermediate_reward = True
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        action = np.array([2, 100e-9])
        state, rewards, terminated, finished, total_reward, full_action, vals = (
            env.step(action)
        )

        # Should have non-zero values
        assert "reflectivity" in vals
        assert "absorption" in vals


class TestCoatingEnvironmentRewards:
    """Test reward computation."""

    def test_compute_reward_basic(self, single_objective_config, materials):
        """Test basic reward computation."""
        env = CoatingEnvironment(single_objective_config, materials)
        state = env.reset()

        # Add some layers
        state.set_layer(0, 100e-9, 2)  # SiO2
        state.set_layer(1, 100e-9, 3)  # aSi

        individual_rewards, vals = env.compute_reward(state, normalised=False)

        assert "reflectivity" in individual_rewards
        assert "reflectivity" in vals
        assert isinstance(individual_rewards["reflectivity"], float)
        assert isinstance(vals["reflectivity"], (float, np.floating))

    def test_compute_reward_normalised(self, basic_config, materials):
        """Test normalized reward computation."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)
        state.set_layer(1, 100e-9, 3)

        individual_rewards, vals = env.compute_reward(state, normalised=True)

        # Normalized rewards should be in a reasonable range
        for param, reward in individual_rewards.items():
            assert isinstance(reward, float)
            # May be outside [0, 1] if outside objective bounds, but should be reasonable
            assert -100 < reward < 100

    def test_compute_reward_with_numpy_state(self, basic_config, materials):
        """Test reward computation with numpy array state."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)

        # Convert to numpy array
        state_array = state.get_array()

        individual_rewards, vals = env.compute_reward(state_array, normalised=False)

        assert "reflectivity" in individual_rewards
        assert "absorption" in individual_rewards

    def test_compute_objective_rewards(self, basic_config, materials):
        """Test objective-specific reward computation."""
        env = CoatingEnvironment(basic_config, materials)

        # Mock objective values
        vals = {
            "reflectivity": 0.95,
            "absorption": 100.0,
            "thermal_noise": 1e-19,
        }

        rewards = env.compute_objective_rewards(vals, normalised=False)

        assert "reflectivity" in rewards
        assert "absorption" in rewards
        assert isinstance(rewards["reflectivity"], float)

    def test_compute_training_reward_standard_mode(self, basic_config, materials):
        """Test training reward computation in standard mode."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)

        objective_weights = {"reflectivity": 0.6, "absorption": 0.4}
        total_reward, vals, individual_rewards = env.compute_training_reward(
            state, objective_weights=objective_weights
        )

        assert isinstance(total_reward, (float, np.floating))
        assert "reflectivity" in vals
        assert "absorption" in vals
        assert "reflectivity" in individual_rewards


class TestCoatingEnvironmentStateValue:
    """Test state value computation (physics)."""

    def test_compute_state_value_basic(self, basic_config, materials):
        """Test basic state value computation."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        # Add a simple coating
        state.set_layer(0, 100e-9, 2)  # SiO2
        state.set_layer(1, 100e-9, 3)  # aSi

        reflectivity, thermal_noise, absorption, thickness, transmission = (
            env.compute_state_value(state)
        )

        assert isinstance(reflectivity, (float, np.floating))
        assert isinstance(absorption, (float, np.floating))
        assert isinstance(thickness, (float, np.floating))
        assert isinstance(transmission, (float, np.floating))
        # thermal_noise can be None if not computed
        assert thermal_noise is None or isinstance(thermal_noise, (float, np.floating))

    def test_compute_state_value_empty_coating(self, basic_config, materials):
        """Test state value for empty coating (all air)."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        # Don't add any layers (all air)
        reflectivity, thermal_noise, absorption, thickness, transmission = (
            env.compute_state_value(state)
        )

        # Empty coating returns substrate properties
        assert isinstance(reflectivity, (float, np.floating))
        assert thermal_noise is None or np.isnan(thermal_noise)
        assert isinstance(absorption, (float, np.floating))
        assert isinstance(thickness, (float, np.floating))

    def test_compute_state_value_with_field_data(self, basic_config, materials):
        """Test state value computation with field data."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)

        result = env.compute_state_value(state, return_field_data=True)

        assert (
            len(result) == 6
        )  # (r, thermal, absorption, thickness, transmission, field_data)


class TestCoatingEnvironmentActionSpace:
    """Test action space sampling."""

    def test_sample_action_space_basic(self, basic_config, materials):
        """Test basic action space sampling."""
        env = CoatingEnvironment(basic_config, materials)

        action = env.sample_action_space()

        assert len(action) == env.n_materials + 1
        assert env.min_thickness <= action[0] <= env.max_thickness
        # One material should be selected (one-hot)
        assert np.sum(action[1:]) == 1.0

    def test_sample_action_space_ignores_air(self, basic_config, materials):
        """Test action sampling with ignore_air_option enabled."""
        basic_config.data.ignore_air_option = True
        env = CoatingEnvironment(basic_config, materials)

        # Sample multiple times to ensure air is never selected
        for _ in range(20):
            action = env.sample_action_space()
            material_idx = np.argmax(action[1:])
            assert material_idx != env.air_material_index

    def test_sample_action_space_ignores_substrate(self, basic_config, materials):
        """Test action sampling with ignore_substrate_option enabled."""
        basic_config.data.ignore_substrate_option = True
        env = CoatingEnvironment(basic_config, materials)

        for _ in range(20):
            action = env.sample_action_space()
            material_idx = np.argmax(action[1:])
            assert material_idx != env.substrate_material_index

    def test_sample_action_space_optical_thickness(self, basic_config, materials):
        """Test action sampling with optical thickness mode."""
        basic_config.data.use_optical_thickness = True
        env = CoatingEnvironment(basic_config, materials)

        action = env.sample_action_space()

        # Optical thickness should be in [0.01, 1.0]
        assert 0.01 <= action[0] <= 1.0


class TestCoatingEnvironmentParetoFront:
    """Test Pareto front tracking."""

    def test_update_pareto_front_single_objective(
        self, single_objective_config, materials
    ):
        """Test Pareto front with single objective (should not update)."""
        env = CoatingEnvironment(single_objective_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)

        objectives = {"reflectivity": 0.95}
        env._stage_pareto_candidate(objectives, state)
        env.flush_pareto_candidates()

        # Single objective should not maintain pareto front
        assert len(env.pareto_front_rewards) == 0

    def test_update_pareto_front_first_point(self, basic_config, materials):
        """Test adding first point to Pareto front."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)

        objectives = {"reflectivity": 0.95, "absorption": 100.0}
        env._stage_pareto_candidate(objectives, state)
        env.flush_pareto_candidates()

        assert len(env.pareto_front_rewards) == 1
        assert len(env.pareto_front_values) == 1

    def test_update_pareto_front_dominated_point(self, basic_config, materials):
        """Test that dominated points are not added."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        state.set_layer(0, 100e-9, 2)

        # Add a good point
        objectives1 = {"reflectivity": 0.99, "absorption": 10.0}
        env._stage_pareto_candidate(objectives1, state)
        env.flush_pareto_candidates()

        # Add a dominated point (worse in both objectives)
        objectives2 = {"reflectivity": 0.90, "absorption": 100.0}
        env._stage_pareto_candidate(objectives2, state)
        env.flush_pareto_candidates()

        # Should still have only 1 point
        assert len(env.pareto_front_rewards) == 1

    def test_update_pareto_front_removes_dominated(self, basic_config, materials):
        """Test that new point removes dominated points."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        # Add first point
        objectives1 = {"reflectivity": 0.90, "absorption": 100.0}
        env._stage_pareto_candidate(objectives1, state)
        env.flush_pareto_candidates()

        # Add dominating point
        objectives2 = {"reflectivity": 0.99, "absorption": 10.0}
        env._stage_pareto_candidate(objectives2, state)
        env.flush_pareto_candidates()

        # Should have only the new point
        assert len(env.pareto_front_rewards) == 1

    def test_get_pareto_front_reward_space(self, basic_config, materials):
        """Test getting Pareto front in reward space."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        objectives = {"reflectivity": 0.95, "absorption": 50.0}
        env._stage_pareto_candidate(objectives, state)
        env.flush_pareto_candidates()

        pareto_front = env.get_pareto_front(space="reward")

        assert len(pareto_front) == 1
        assert len(pareto_front[0]) == 2  # (reward_vector, state)

    def test_get_pareto_front_value_space(self, basic_config, materials):
        """Test getting Pareto front in value space."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        objectives = {"reflectivity": 0.95, "absorption": 50.0}
        env._stage_pareto_candidate(objectives, state)
        env.flush_pareto_candidates()

        pareto_front = env.get_pareto_front(space="value")

        assert len(pareto_front) == 1


class TestCoatingEnvironmentConstrainedTraining:
    """Test constrained training functionality."""

    def test_enable_constrained_training(self, basic_config, materials):
        """Test enabling constrained training mode."""
        env = CoatingEnvironment(basic_config, materials)

        env.enable_constrained_training(
            warmup_episodes_per_objective=100,
            steps_per_objective=5,
            episodes_per_step=200,
            constraint_penalty=15.0,
        )

        assert env.use_constrained_training is True
        assert env.warmup_episodes_per_objective == 100
        assert env.steps_per_objective == 5
        assert env.constraint_penalty == 15.0

    def test_compute_constraint_penalty(self, basic_config, materials):
        """Test constraint penalty computation."""
        env = CoatingEnvironment(basic_config, materials)
        env.constraint_penalty = 10.0
        env.constraints = {"reflectivity": 0.5}  # Require normalized reward >= 0.5

        vals = {"reflectivity": 0.90, "absorption": 50.0}
        base_rewards = {
            "reflectivity": 0.3,
            "absorption": 0.7,
        }  # reflectivity violates constraint

        penalty = env._compute_constraint_penalty(vals, base_rewards)

        # Should have penalty for reflectivity constraint violation
        assert penalty > 0

    def test_constraint_range_falls_back_on_a_sparse_front(
        self, basic_config, materials
    ):
        """Too few front points to measure a spread: use objective_bounds."""
        env = CoatingEnvironment(basic_config, materials)
        env.enable_constrained_training(constraint_anchor_mode="absolute")
        env.pareto_front_rewards = [([0.4, 0.6], None), ([0.8, 0.2], None)]

        assert env.constraint_range("reflectivity") == (0.0, 1.0)

    def test_constraint_range_spans_the_front_plus_extensions(
        self, basic_config, materials
    ):
        """Range is the front's own spread, widened by the two fractions."""
        env = CoatingEnvironment(basic_config, materials)
        env.enable_constrained_training(
            constraint_extend_low=0.1, constraint_extend_high=0.5
        )
        # reflectivity spans 0.2 -> 0.7, so a width of 0.5
        env.pareto_front_rewards = [([0.2 + 0.05 * i, 0.5], None) for i in range(11)]

        low, high = env.constraint_range("reflectivity")
        assert low == pytest.approx(0.2 - 0.1 * 0.5)
        assert high == pytest.approx(0.7 + 0.5 * 0.5)

    def test_constraint_range_is_invariant_to_the_reward_scale(
        self, basic_config, materials
    ):
        """An affine rescale of the reward moves the range with it, not within it."""
        env = CoatingEnvironment(basic_config, materials)
        env.enable_constrained_training()
        front = [0.30 + 0.02 * i for i in range(11)]
        env.pareto_front_rewards = [([r, 0.5], None) for r in front]
        low, high = env.constraint_range("reflectivity")

        # Same designs under bounds twice as wide, offset by 0.1
        env.pareto_front_rewards = [([0.1 + 2 * r, 0.5], None) for r in front]
        low2, high2 = env.constraint_range("reflectivity")

        assert low2 == pytest.approx(0.1 + 2 * low)
        assert high2 == pytest.approx(0.1 + 2 * high)

    def test_update_warmup_best(self, basic_config, materials, capsys):
        """Test warmup best reward tracking."""
        env = CoatingEnvironment(basic_config, materials)

        env.update_warmup_best("reflectivity", 0.8)
        capsys.readouterr()

        assert env.warmup_best_rewards["reflectivity"] == 0.8

        # Update with better value
        env.update_warmup_best("reflectivity", 0.9)
        assert env.warmup_best_rewards["reflectivity"] == 0.9


class TestCoatingEnvironmentParetoBonus:
    """Test Pareto dominance bonus."""

    def test_enable_pareto_bonus(self, basic_config, materials):
        """Test enabling Pareto bonus."""
        env = CoatingEnvironment(basic_config, materials)

        env.enable_pareto_bonus(bonus=2.0)

        assert env.use_pareto_bonus is True
        assert env.pareto_dominance_bonus == 2.0

    def test_compute_pareto_dominance_bonus_no_front(self, basic_config, materials):
        """Test Pareto bonus with empty front."""
        env = CoatingEnvironment(basic_config, materials)
        env.enable_pareto_bonus(bonus=1.0)

        vals = {"reflectivity": 0.95, "absorption": 50.0}
        bonus = env._compute_pareto_dominance_bonus(vals)

        # With hypervolume-based bonus, first point creates hypervolume improvement from 0
        assert bonus > 0.0

    def test_compute_pareto_dominance_bonus_with_dominated_points(
        self, basic_config, materials
    ):
        """Test Pareto bonus when dominating existing points."""
        env = CoatingEnvironment(basic_config, materials)
        env.enable_pareto_bonus(bonus=1.0)

        state = env.reset()

        # Add some inferior points to pareto front
        objectives1 = {"reflectivity": 0.90, "absorption": 100.0}
        env._stage_pareto_candidate(objectives1, state)
        env.flush_pareto_candidates()

        # Compute bonus for dominating point
        vals = {"reflectivity": 0.99, "absorption": 10.0}
        bonus = env._compute_pareto_dominance_bonus(vals)

        # Bonus is based on hypervolume improvement, should be positive
        assert bonus > 0.0


class TestCoatingEnvironmentStateMethods:
    """Test state getter/setter methods."""

    def test_get_state(self, basic_config, materials):
        """Test getting current state."""
        env = CoatingEnvironment(basic_config, materials)
        state = env.reset()

        retrieved_state = env.get_state()

        assert retrieved_state is state

    def test_set_state(self, basic_config, materials):
        """Test setting state."""
        env = CoatingEnvironment(basic_config, materials)
        env.reset()

        # Create new state
        new_state = CoatingState(
            max_layers=10,
            n_materials=len(materials),
            air_material_index=0,
            substrate_material_index=1,
            materials=materials,
        )
        new_state.set_layer(0, 200e-9, 2)

        env.set_state(new_state)

        # Verify state was copied
        retrieved = env.get_state()
        thickness, material = retrieved.get_layer(0)
        assert np.isclose(thickness, 200e-9)
        assert material == 2

    def test_get_parameter_names(self, basic_config, materials):
        """Test getting parameter names."""
        env = CoatingEnvironment(basic_config, materials)

        params = env.get_parameter_names()

        assert params == ["reflectivity", "absorption"]


class TestCoatingEnvironmentDominance:
    """Test dominance checking."""

    def test_dominates_reward_space(self, basic_config, materials):
        """Test dominance check in reward space (always maximize)."""
        import numpy as np

        from coatopt.utils.metrics import dominates

        obj1 = np.array([0.8, 0.9])  # Better in both
        obj2 = np.array([0.5, 0.6])

        assert dominates(obj1, obj2, maximize=True) is True
        assert dominates(obj2, obj1, maximize=True) is False

    def test_dominates_value_space(self, basic_config, materials):
        """Test dominance check in value space (use objective_directions)."""
        import numpy as np

        from coatopt.utils.metrics import dominates_mixed

        # reflectivity: maximize, absorption: minimize
        obj1 = np.array([0.99, 10.0])  # Better reflectivity, better absorption
        obj2 = np.array([0.95, 50.0])

        objective_directions = [True, False]  # reflectivity: max, absorption: min
        assert dominates_mixed(obj1, obj2, objective_directions) is True

    def test_dominates_non_dominated(self, basic_config, materials):
        """Test that non-dominated points are correctly identified."""
        import numpy as np

        from coatopt.utils.metrics import dominates_mixed

        # One better in first objective, other better in second
        obj1 = np.array([0.99, 100.0])
        obj2 = np.array([0.90, 10.0])

        objective_directions = [True, False]  # reflectivity: max, absorption: min
        assert dominates_mixed(obj1, obj2, objective_directions) is False
        assert dominates_mixed(obj2, obj1, objective_directions) is False

    def test_dominates_equal_points(self, basic_config, materials):
        """Test that equal points don't dominate each other."""
        import numpy as np

        from coatopt.utils.metrics import dominates

        obj1 = np.array([0.95, 50.0])
        obj2 = np.array([0.95, 50.0])

        assert dominates(obj1, obj2, maximize=True) is False


class TestCoatingEnvironmentObservedBounds:
    """Test observed value bounds tracking."""

    def test_update_observed_bounds(self, basic_config, materials):
        """Test updating observed bounds during training."""
        env = CoatingEnvironment(basic_config, materials)

        vals1 = {"reflectivity": 0.90, "absorption": 100.0}
        env.update_observed_bounds(vals1)

        assert env.observed_value_bounds["reflectivity"]["min"] == 0.90
        assert env.observed_value_bounds["reflectivity"]["max"] == 0.90
        assert env.observed_value_bounds["absorption"]["min"] == 100.0

        # Update with different values
        vals2 = {"reflectivity": 0.95, "absorption": 50.0}
        env.update_observed_bounds(vals2)

        assert env.observed_value_bounds["reflectivity"]["min"] == 0.90
        assert env.observed_value_bounds["reflectivity"]["max"] == 0.95
        assert env.observed_value_bounds["absorption"]["min"] == 50.0

    def test_update_observed_bounds_handles_nan(self, basic_config, materials):
        """Test that NaN values are ignored when updating bounds."""
        env = CoatingEnvironment(basic_config, materials)

        vals = {"reflectivity": np.nan, "absorption": 100.0}
        env.update_observed_bounds(vals)

        # reflectivity bounds should remain at infinity
        assert env.observed_value_bounds["reflectivity"]["min"] == np.inf
        assert env.observed_value_bounds["absorption"]["min"] == 100.0


def test_beam_parameters_configuration(materials):
    """Test beam parameters (wBeam, beam_radius, frequency, temperature) in DataConfig and environment."""
    data = DataConfig(
        n_layers=10,
        wavelength=1550e-9,
        wBeam=0.045,  # 45 mm beam radius
        frequency=200.0,
        temperature=300.0,
    )
    env = CoatingEnvironment(Config(data=data, training=TrainingConfig()), materials)
    assert env.light_wavelength == 1550e-9
    assert env.wBeam == 0.045
    assert env.frequency == 200.0
    assert env.Temp == 300.0

    # Test mm to meters conversion if beam_radius > 1.0 (e.g. 62.0 mm)
    data_mm = DataConfig(
        n_layers=10,
        wBeam=62.0,  # 62 mm -> should convert to 0.062 m
    )
    env_mm = CoatingEnvironment(
        Config(data=data_mm, training=TrainingConfig()), materials
    )
    assert abs(env_mm.wBeam - 0.062) < 1e-6


def test_load_config_beam_parameters(tmp_path):
    """Test parsing beam parameters from INI configuration file."""
    from coatopt.utils.configs import load_config

    config_content = """
[data]
n_layers = 10
wavelength = 1550
wBeam = 0.05
frequency = 120.0
temperature = 295.0

[general]
save_dir = runs/test
run_name = test_run
"""
    config_file = tmp_path / "config_test.ini"
    config_file.write_text(config_content)

    cfg = load_config(str(config_file))
    assert abs(cfg.data.wavelength - 1550e-9) < 1e-12
    assert abs(cfg.data.wBeam - 0.05) < 1e-6
    assert abs(cfg.data.beam_radius - 0.05) < 1e-6
    assert cfg.data.frequency == 120.0
    assert cfg.data.temperature == 295.0


class TestParetoArchiveEpsilon:
    """Test the epsilon-box Pareto archive."""

    @staticmethod
    def _archive(eps, rewards):
        """Feed reward vectors through flush() one batch at a time."""
        env = CoatingEnvironment.__new__(CoatingEnvironment)
        env.multi_objective = True
        env.pareto_epsilon = eps
        env.pareto_front_rewards = []
        env.pareto_front_values = []
        env.pareto_front_episodes = []
        env.pending_pareto_candidates = []
        env._front_version = 0
        env._crowding_cache = None
        for start in range(0, len(rewards), 8):
            for i, r in enumerate(rewards[start : start + 8], start):
                env.pending_pareto_candidates.append((r, r * 2.0, None, f"ep{i}"))
            env.flush_pareto_candidates()
        return env

    @staticmethod
    def _spread_front(n=400, seed=0):
        """Points scattered over a concave 3-objective trade-off surface."""
        rng = np.random.default_rng(seed)
        u, v = rng.random(n), rng.random(n)
        return np.stack([u, v * (1 - u), (1 - u) * (1 - v)], axis=1)

    def test_epsilon_bounds_the_archive(self):
        """A coarser grid must never store more points than a finer one."""
        rewards = self._spread_front()
        sizes = [
            len(self._archive(eps, rewards).pareto_front_rewards)
            for eps in (0.01, 0.05, 0.1)
        ]
        assert sizes == sorted(sizes, reverse=True), sizes
        assert sizes[-1] < len(rewards)

    def test_one_point_per_box_and_no_dominated_box(self):
        """The two invariants the archive is supposed to maintain."""
        from coatopt.environments.environment import _dominated_by

        eps = 0.05
        env = self._archive(eps, self._spread_front())
        stored = np.array([r for r, _ in env.pareto_front_rewards])
        boxes = np.floor(stored / eps)
        assert len({tuple(b) for b in boxes}) == len(boxes)
        assert not _dominated_by(boxes, boxes).any()

    def test_parallel_front_lists_stay_aligned(self):
        """Rewards, values and episodes are indexed together elsewhere."""
        env = self._archive(0.05, self._spread_front())
        assert (
            len(env.pareto_front_rewards)
            == len(env.pareto_front_values)
            == len(env.pareto_front_episodes)
        )
        for (reward, _), (value, _) in zip(
            env.pareto_front_rewards, env.pareto_front_values
        ):
            assert np.allclose(np.array(value), np.array(reward) * 2.0)

    def test_epsilon_zero_keeps_every_non_dominated_point(self):
        """eps = 0 must reproduce plain non-dominated filtering."""
        from coatopt.environments.environment import _dominated_by

        rewards = self._spread_front(n=200, seed=1)
        env = self._archive(0.0, rewards)
        stored = np.array([r for r, _ in env.pareto_front_rewards])
        expected = rewards[~_dominated_by(rewards, rewards)]
        assert len(stored) == len(expected)
        assert not _dominated_by(stored, stored).any()

    def test_better_point_replaces_the_incumbent_in_its_box(self):
        """A box keeps its best member, not whichever arrived first."""
        eps = 0.1
        weak = np.array([[0.51, 0.51, 0.51]])
        strong = np.array([[0.59, 0.59, 0.59]])  # same box, strictly better
        env = self._archive(eps, np.vstack([weak, strong]))
        stored = np.array([r for r, _ in env.pareto_front_rewards])
        assert len(stored) == 1
        assert np.allclose(stored[0], strong[0])

    def test_legacy_archive_with_several_points_per_box_is_collapsed(self):
        """An archive restored from a pre-epsilon checkpoint gets compacted."""
        eps = 0.1
        env = CoatingEnvironment.__new__(CoatingEnvironment)
        env.multi_objective = True
        env.pareto_epsilon = eps
        crowded = [[0.51, 0.51, 0.51], [0.52, 0.52, 0.52], [0.53, 0.53, 0.53]]
        env.pareto_front_rewards = [(r, None) for r in crowded]
        env.pareto_front_values = [(r, None) for r in crowded]
        env.pareto_front_episodes = [None] * len(crowded)
        env._front_version = 0
        env._crowding_cache = None
        env.pending_pareto_candidates = [
            (np.array([0.05, 0.95, 0.05]), np.zeros(3), None, None)
        ]
        env.flush_pareto_candidates()
        stored = np.array([r for r, _ in env.pareto_front_rewards])
        boxes = np.floor(stored / eps)
        assert len({tuple(b) for b in boxes}) == len(boxes)
        # The best of the three crowded points is the one that survives
        assert any(np.allclose(s, [0.53, 0.53, 0.53]) for s in stored)


class TestReferenceConstraints:
    """Test constraint thresholds drawn from an archived design."""

    @staticmethod
    def _env(basic_config, materials, **kw):
        env = CoatingEnvironment(basic_config, materials)
        env.enable_constrained_training(constraint_source="reference", **kw)
        env.is_warmup = False
        return env

    @staticmethod
    def _front(env, n=40, seed=0):
        """A concave 2-objective front, so most threshold pairs are infeasible."""
        rng = np.random.default_rng(seed)
        u = np.sort(rng.random(n))
        pts = np.stack([u, 1.0 - u**2], axis=1)
        env.pareto_front_rewards = [(list(p), None) for p in pts]
        env._front_version += 1
        return pts

    def test_rejects_an_unknown_source(self, basic_config, materials):
        env = CoatingEnvironment(basic_config, materials)
        with pytest.raises(ValueError, match="constraint_source"):
            env.enable_constrained_training(constraint_source="elsewhere")

    def test_returns_none_while_the_front_is_too_small(self, basic_config, materials):
        """Caller needs the fallback signal, not a guess off two points."""
        env = self._env(basic_config, materials)
        env.pareto_front_rewards = [([0.4, 0.6], None), ([0.8, 0.2], None)]
        assert env.constraint_reference("reflectivity") is None

    def test_constrains_every_objective_but_the_target(self, basic_config, materials):
        env = self._env(basic_config, materials)
        self._front(env)
        c = env.constraint_reference("reflectivity", randomise=False)
        assert set(c) == set(env.optimise_parameters) - {"reflectivity"}

    def test_thresholds_are_met_by_the_point_they_came_from(
        self, basic_config, materials
    ):
        """The whole point: with no extension the subproblem always has an answer."""
        env = self._env(basic_config, materials, constraint_ref_extend=0.0)
        front = self._front(env)
        idx = env.optimise_parameters.index("absorption")
        for _ in range(50):
            c = env.constraint_reference("reflectivity", randomise=False)
            assert (front[:, idx] >= c["absorption"] - 1e-12).any()

    def test_extension_asks_for_more_than_its_reference(self, basic_config, materials):
        """Non-zero extend must push past the point, or it exerts no pressure."""
        env = self._env(basic_config, materials, constraint_ref_extend=1.0)
        front = self._front(env)
        idx = env.optimise_parameters.index("absorption")
        strictly_better = 0
        for _ in range(200):
            c = env.constraint_reference("reflectivity", randomise=False)
            # No archived point sits exactly on the threshold once extended
            if not np.any(np.isclose(front[:, idx], c["absorption"])):
                strictly_better += 1
        assert strictly_better > 0

    def test_reference_beats_the_box_on_feasibility(self, basic_config, materials):
        """The claim the scheme rests on, on a deliberately concave front."""
        env = self._env(basic_config, materials, constraint_ref_extend=0.0)
        front = self._front(env, n=60)
        idx = env.optimise_parameters.index("absorption")

        def feasible(threshold):
            return bool((front[:, idx] >= threshold - 1e-12).any())

        ref = sum(
            feasible(
                env.constraint_reference("reflectivity", randomise=False)["absorption"]
            )
            for _ in range(300)
        )
        env.constraint_extend_low = env.constraint_extend_high = 0.2
        lo, hi = env.constraint_range("absorption")
        box = sum(feasible(np.random.uniform(lo, hi)) for _ in range(300))
        assert ref == 300
        assert box < ref

    def test_crowding_favours_the_sparse_stretch(self, basic_config, materials):
        """Sampling weight must move toward where the front is thin."""
        env = self._env(basic_config, materials)
        # 30 points crammed into [0, 0.1], 10 spread across [0.5, 1.0]
        dense = np.linspace(0.0, 0.1, 30)
        sparse = np.linspace(0.5, 1.0, 10)
        xs = np.concatenate([dense, sparse])
        env.pareto_front_rewards = [([x, 1.0 - x], None) for x in xs]
        env._front_version += 1
        weights, gaps, _ = env._front_crowding()
        assert weights[30:].sum() > weights[:30].sum()
        assert gaps[30:, 0].mean() > gaps[:30, 0].mean()

    def test_crowding_is_cached_until_the_front_changes(self, basic_config, materials):
        env = self._env(basic_config, materials)
        self._front(env)
        w1, _, _ = env._front_crowding()
        w2, _, _ = env._front_crowding()
        assert w1 is w2
        self._front(env, n=41, seed=1)
        assert env._front_crowding()[0] is not w1


def test_observation_scaling_puts_columns_on_a_common_scale(materials):
    """max_thickness scales thickness, n and k onto comparable ranges."""
    state = CoatingState(max_layers=4, n_materials=len(materials), materials=materials)
    state.set_layer(0, 0.01, 1)
    state.set_layer(1, 0.40, 3)

    raw = state.get_observation_tensor(pre_type="lstm").view(4, -1)
    scaled = state.get_observation_tensor(pre_type="lstm", max_thickness=0.40).view(
        4, -1
    )

    # Thickness reaches the top of its own range instead of a fraction of it
    assert raw[1, 0] == pytest.approx(0.40)
    assert scaled[1, 0] == pytest.approx(1.0)

    # n and k both land in [0, 1], and k now separates the materials rather
    # than sitting at ~0 for everything but the most absorbing one
    for col in (-2, -1):
        assert scaled[:, col].min() >= 0.0
        assert scaled[:, col].max() == pytest.approx(1.0)
    assert scaled[0, -1] > 0.05, "low-k material should not collapse onto zero"


def test_observation_array_matches_observation_tensor(materials):
    state = CoatingState(max_layers=6, n_materials=len(materials), materials=materials)
    state.set_layer(0, 0.10, 1)
    state.set_layer(1, 0.25, 2)
    state.observation_array(0.40)  # populate the cache before mutating
    state.set_layer(2, 0.40, 3)
    clone = state.copy()
    clone.set_layer(3, 0.15, 1)

    for st in (state, clone):
        ref = st.get_observation_tensor(pre_type="lstm", max_thickness=0.40).view(6, -1)
        assert np.allclose(st.observation_array(0.40), ref.numpy(), atol=1e-6)
    assert state.observation_array(0.40)[3, 0] == 0.0
    assert clone.observation_array(0.40)[3, 0] > 0.0


def test_observation_scaling_keeps_padding_distinguishable(materials):
    """A layer at min_thickness must not scale down onto the padding value,
    since the sequence encoders count placed layers with thickness > 0."""
    state = CoatingState(max_layers=6, n_materials=len(materials), materials=materials)
    state.set_layer(0, 0.01, 1)
    state.set_layer(1, 0.25, 2)
    state.set_layer(2, 0.01, 3)

    scaled = state.get_observation_tensor(pre_type="lstm", max_thickness=0.40).view(
        6, -1
    )
    assert int((scaled[:, 0] > 0).sum()) == 3
    assert scaled[3:, 0].abs().max() == 0.0


def test_observation_scaling_is_invariant_to_the_thickness_range(materials):
    """The same fraction of the range gives the same observation at any range."""
    a = CoatingState(max_layers=3, n_materials=len(materials), materials=materials)
    b = CoatingState(max_layers=3, n_materials=len(materials), materials=materials)
    a.set_layer(0, 0.20, 2)  # half of a 0.40 range
    b.set_layer(0, 0.40, 2)  # half of a 0.80 range

    obs_a = a.get_observation_tensor(pre_type="lstm", max_thickness=0.40)
    obs_b = b.get_observation_tensor(pre_type="lstm", max_thickness=0.80)
    assert np.allclose(obs_a.numpy(), obs_b.numpy())


class TestConstraintSpread:
    """Test that constraint violations are measured in per-objective units."""

    @staticmethod
    def _env(basic_config, materials, **kw):
        env = CoatingEnvironment(basic_config, materials)
        env.enable_constrained_training(**kw)
        env.is_warmup = False
        return env

    @staticmethod
    def _front(env, spread_a=1.0, spread_b=0.1, n=40):
        """A front deliberately stretched much further in one objective."""
        u = np.linspace(0.0, 1.0, n)
        pts = np.stack([u * spread_a, (1.0 - u) * spread_b], axis=1)
        env.pareto_front_rewards = [(list(p), None) for p in pts]
        env._front_version += 1
        return pts

    def test_falls_back_to_one_while_the_front_is_too_small(
        self, basic_config, materials
    ):
        """Below the measurement threshold the penalty must be unchanged."""
        env = self._env(basic_config, materials)
        env.pareto_front_rewards = [([0.4, 0.6], None), ([0.8, 0.2], None)]
        for obj in env.optimise_parameters:
            assert env.constraint_spread(obj) == 1.0

    def test_measures_each_objective_own_spread(self, basic_config, materials):
        env = self._env(basic_config, materials)
        self._front(env, spread_a=1.0, spread_b=0.1)
        a, b = env.optimise_parameters
        assert env.constraint_spread(a) == pytest.approx(1.0)
        assert env.constraint_spread(b) == pytest.approx(0.1)

    def test_spread_only_ever_grows(self, basic_config, materials):
        """A displaced extreme must not rescale designs already scored."""
        env = self._env(basic_config, materials)
        a = env.optimise_parameters[0]
        self._front(env, spread_a=1.0)
        assert env.constraint_spread(a) == pytest.approx(1.0)

        self._front(env, spread_a=0.3)  # front shrinks back
        assert env.constraint_spread(a) == pytest.approx(1.0)

        self._front(env, spread_a=2.0)  # but still tracks growth
        assert env.constraint_spread(a) == pytest.approx(2.0)

    def test_equal_relative_shortfalls_cost_the_same(self, basic_config, materials):
        """Equal relative shortfalls cost the same in every objective."""
        env = self._env(basic_config, materials, constraint_penalty=1.0)
        wide, narrow = env.optimise_parameters
        self._front(env, spread_a=1.0, spread_b=0.1)

        # Half of each objective's own range
        env.constraints = {wide: 0.5}
        p_wide = env._compute_constraint_penalty({}, {wide: 0.0, narrow: 0.0})
        env.constraints = {narrow: 0.05}
        p_narrow = env._compute_constraint_penalty({}, {wide: 0.0, narrow: 0.0})
        assert p_wide == pytest.approx(p_narrow)
        assert p_wide == pytest.approx(0.5)

    def test_met_constraints_are_still_free(self, basic_config, materials):
        env = self._env(basic_config, materials, constraint_penalty=1.0)
        wide, narrow = env.optimise_parameters
        self._front(env)
        env.constraints = {wide: 0.5, narrow: 0.05}
        assert env._compute_constraint_penalty({}, {wide: 0.9, narrow: 0.09}) == 0.0


class TestEvaluationCounter:
    """Test that the search's real budget is counted, not episodes."""

    @staticmethod
    def _env(materials, intermediate):
        data = DataConfig(
            n_layers=10,
            min_thickness=0.01,
            max_thickness=0.4,
            use_optical_thickness=True,
            optimise_parameters=["reflectivity", "absorption"],
            optimise_targets={"reflectivity": 1.0, "absorption": 0.0},
            objective_bounds={
                "reflectivity": [0.0, 0.999999],
                "absorption": [50000, 1e-3],
            },
            use_intermediate_reward=intermediate,
            combine="sum",
        )
        env = CoatingEnvironment(
            Config(data=data, training=TrainingConfig()), materials
        )
        env.reset()
        return env

    @staticmethod
    def _episode(env, n_layers=10):
        rng = np.random.default_rng(0)
        for _ in range(n_layers):
            mat = int(rng.integers(1, env.n_materials))
            *_, finished, _, _, _ = env.step([mat, float(rng.uniform(0.05, 0.35))])
            if finished:
                break

    def test_terminal_reward_costs_one_evaluation(self, materials):
        env = self._env(materials, intermediate=False)
        self._episode(env)
        assert env.n_evaluations == 1

    def test_intermediate_reward_costs_one_per_layer(self, materials):
        """An intermediate-reward episode spends one evaluation per layer."""
        env = self._env(materials, intermediate=True)
        self._episode(env)
        assert env.n_evaluations == 10

    def test_counter_accumulates_across_episodes(self, materials):
        env = self._env(materials, intermediate=False)
        for _ in range(3):
            env.reset()
            self._episode(env)
        assert env.n_evaluations == 3
