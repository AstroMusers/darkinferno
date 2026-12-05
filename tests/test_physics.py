import math
import unittest
from dataclasses import replace
from decimal import Decimal, localcontext
from unittest.mock import patch

import numpy as np
import pytest
import scipy.integrate

from darkinferno.physics import (
    GEV_IN_KG,
    BOLTZMANN_CONSTANT,
    GRAVITATIONAL_CONSTANT,
    central_temperature_response,
    containment_transition_mass,
    dark_matter_scale_radius,
    dimensionless_central_response,
    evolve_temperature,
    fixed_source_margin_power,
    diagnostic_temperature_power,
    gaussian_enclosed_fraction,
    phase_radius,
    radial_temperature_shape_ratio,
    response_transition_mass,
    sampled_phase_radius,
    solve_steady_state,
    steady_temperature_profile,
    thermal_response_completeness,
    volumetric_heating,
)
from darkinferno.scenarios import SCENARIOS, get_scenario


@pytest.mark.parametrize('workflow', ['scale', 'steady', 'phase'])
def test_thermal_input_validation_reuses_shared_predicate(workflow, monkeypatch):
    from unittest.mock import Mock
    import darkinferno.physics as physics
    from tdpy.numerics import has_masked_or_complex_values

    if workflow == 'scale':
        values = [5500., 13000., 1.78e-24]  # [K, kg m^-3, kg]
        invoke = lambda arguments: physics.dark_matter_scale_radius(*arguments)
    elif workflow == 'steady':
        values = [1.78e-24, 1e8]  # [kg, W]
        scenario = get_scenario('mars-core-reference')
        invoke = lambda arguments: physics.solve_steady_state(scenario, *arguments, iterations=2)
    else:
        values = [np.array([0., 5., 10.]), np.array([6., 5., 0.]), 5.]  # [m, K, K]
        invoke = lambda arguments: physics.sampled_phase_radius(*arguments)
    monkeypatch.setattr(physics, 'has_masked_or_complex_values',
                        lambda value: np.ma.is_masked(value) or np.iscomplexobj(value))
    expected = invoke(values)
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(physics, 'has_masked_or_complex_values', shared)
    assert invoke(values) == expected
    assert all(call.args[0] is value for call, value in zip(shared.call_args_list, values))
    for position in range(len(values)):
        for invalid_kind in ('masked', 'complex'):
            invalid = list(values)
            invalid[position] = (np.ma.array(values[position], mask=True) if invalid_kind == 'masked'
                                 else np.asarray(values[position]).astype(complex))
            shared.reset_mock()
            with pytest.raises(ValueError, match='unmasked'):
                invoke(invalid)
            assert len(shared.call_args_list) == position + 1
            assert all(call.args[0] is value for call, value in zip(shared.call_args_list, invalid))


def test_scenarios_reuse_gordion_radii_in_fresh_import():
    import subprocess
    import sys

    code = '''
from unittest.mock import patch
import gordion.bodies as bodies
with patch.object(bodies, "solar_system_bodies", wraps=bodies.solar_system_bodies) as shared:
    from darkinferno.scenarios import get_scenario
    scenario = get_scenario("mars-core-reference")
    shared.assert_called_once_with()
    assert scenario.radius_m == 3.3895e6 and type(scenario.radius_m) is float
    assert scenario.mass_kg == 6.4171e23 and type(scenario.mass_kg) is float
    assert scenario.thermal_radius_m == 1.83e6
    assert scenario.conductivity_w_m_k == 40.0
    moon = get_scenario("moon-inner-core")
    assert moon.radius_m == 1.7374e6 and type(moon.radius_m) is float
    assert moon.mass_kg == 7.346e22 and moon.mass_kg != bodies.MOON_MASS_KG
    assert moon.thermal_radius_m == 240_000.0
    assert moon.conductivity_w_m_k == 40.0
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_reference_scenarios_share_latent_heat_without_restricting_overrides():
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from darkinferno import scenarios

    source = Path(scenarios.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'reference_latent_heat_j_kg']
    assert len(calls) == 3
    shared = Mock(wraps=scenarios.reference_latent_heat_j_kg)
    for call in calls:
        expression = ast.Expression(body=call)
        assert eval(compile(expression, str(source), 'eval'), {'reference_latent_heat_j_kg': shared}) == 247_000.0
    assert shared.call_count == 3
    assert type(scenarios.reference_latent_heat_j_kg()) is float
    for name in ('earth-inner-core', 'moon-inner-core', 'mars-core-reference'):
        scenario = get_scenario(name)
        assert scenario.latent_heat_j_kg == 247_000.0  # [J kg^-1]
        assert type(scenario.latent_heat_j_kg) is float
        assert replace(scenario, latent_heat_j_kg=300_000.0).latent_heat_j_kg == 300_000.0  # [J kg^-1]
        assert scenario.latent_heat_j_kg == 247_000.0  # [J kg^-1]


def test_latent_heat_capacity_preserves_original_normalizations():
    from darkinferno.physics import latent_heat_capacity
    from astropy import units as units

    for dtype in (np.float32, np.float64):
        for kind in ('array', 'scalar', 'masked', 'quantity'):
            for use_numpy_sqrt in (False, True):
                temperature = np.array([2000., 2050., 2100., np.nan], dtype=dtype)  # [K]
                phase_temperature, width, latent_heat = dtype(2050.), dtype(50.), dtype(247000.)
                if kind == 'scalar':
                    temperature = temperature[1]
                elif kind == 'masked':
                    temperature = np.ma.array(temperature, mask=[False, True, False, False])
                elif kind == 'quantity':
                    temperature, phase_temperature, width = (temperature * units.K, phase_temperature * units.K,
                                                              width * units.K)
                    latent_heat *= units.J / units.kg
                original = temperature.copy()
                norm = np.sqrt(2.0 * np.pi) if use_numpy_sqrt else math.sqrt(2.0 * math.pi)
                expected = latent_heat / (norm * width) * np.exp(
                    -((temperature - phase_temperature)**2) / (2.0 * width**2))
                actual = latent_heat_capacity(temperature, latent_heat, phase_temperature, width,
                                              use_numpy_sqrt=use_numpy_sqrt)
                np.testing.assert_array_equal(actual, expected)
                assert type(actual) is type(expected)
                assert np.asarray(actual).dtype == np.asarray(expected).dtype
                np.testing.assert_array_equal(temperature, original)


@pytest.mark.parametrize('use_numpy_sqrt', [False, True])
def test_latent_heat_capacity_uses_matching_normalization(use_numpy_sqrt, monkeypatch):
    from unittest.mock import Mock
    import darkinferno.physics as physics
    from tdpy.statistics import standard_gaussian_integral

    assert physics.standard_gaussian_integral is standard_gaussian_integral
    shared = Mock(wraps=standard_gaussian_integral)
    monkeypatch.setattr(physics, 'standard_gaussian_integral', shared)
    actual = physics.latent_heat_capacity(2050., 247000., 2050., 50., use_numpy_sqrt=use_numpy_sqrt)
    normalization = np.sqrt(2.0 * np.pi) if use_numpy_sqrt else math.sqrt(2.0 * math.pi)
    assert actual == 247000. / (normalization * 50.)
    shared.assert_called_once_with(**({'use_numpy': True} if use_numpy_sqrt else {}))


def test_thermal_evolution_reuses_latent_heat_capacity():
    from unittest.mock import Mock
    import darkinferno.physics as physics

    scenario = get_scenario('moon-inner-core')
    options = dict(scenario=scenario, dark_matter_mass_kg=1e3 * GEV_IN_KG, heat_flow_w=1e10,
                   initial_temperature_k=scenario.initial_temperature_k,
                   conductivity_w_m_k=scenario.conductivity_w_m_k, end_time_years=1e6,
                   time_step_years=1e5, radial_cells=60, sample_every=1)
    helper = physics.latent_heat_capacity
    def original(temperature, latent_heat, phase_temperature, width):
        return latent_heat / (math.sqrt(2.0 * math.pi) * width) * np.exp(
            -((temperature - phase_temperature)**2) / (2.0 * width**2))
    with patch.object(physics, 'latent_heat_capacity', original):
        expected = physics.evolve_temperature(**options)
    shared = Mock(wraps=helper)
    with patch.object(physics, 'latent_heat_capacity', shared):
        actual = physics.evolve_temperature(**options)
    assert actual == expected
    assert shared.call_count == 10
    assert all(not call.kwargs for call in shared.call_args_list)


def test_thermal_scale_radius_uses_shared_rounded_gravitational_constant():
    import darkinferno.physics as physics
    from tdpy.astro import rounded_gravitational_constant_si

    assert physics.rounded_gravitational_constant_si is rounded_gravitational_constant_si
    assert physics.GRAVITATIONAL_CONSTANT == rounded_gravitational_constant_si() == 6.67e-11
    assert type(physics.GRAVITATIONAL_CONSTANT) is float
    inputs = (5500.0, 13000.0, 1.78e-24)  # [K], [kg m^-3], [kg]
    with patch.object(physics, 'GRAVITATIONAL_CONSTANT', 6.67e-11):
        expected = physics.dark_matter_scale_radius(*inputs)
    assert physics.dark_matter_scale_radius(*inputs) == expected


def test_thermal_gravitational_constant_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.astro
assert callable(tdpy.astro.rounded_gravitational_constant_si)
from darkinferno.physics import GRAVITATIONAL_CONSTANT, dark_matter_scale_radius
assert GRAVITATIONAL_CONSTANT == 6.67e-11 and type(GRAVITATIONAL_CONSTANT) is float
assert dark_matter_scale_radius(5500., 13000., 1.78e-24) > 0
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_thermal_scale_radius_uses_shared_rounded_boltzmann_constant():
    import darkinferno.physics as physics
    from tdpy.astro import rounded_boltzmann_constant_j_per_k

    assert physics.rounded_boltzmann_constant_j_per_k is rounded_boltzmann_constant_j_per_k
    assert physics.BOLTZMANN_CONSTANT == rounded_boltzmann_constant_j_per_k() == 1.38e-23  # [J K^-1]
    assert type(physics.BOLTZMANN_CONSTANT) is float
    inputs = (5500.0, 13000.0, 1.78e-24)  # [K], [kg m^-3], [kg]
    with patch.object(physics, 'BOLTZMANN_CONSTANT', 1.38e-23):
        expected = physics.dark_matter_scale_radius(*inputs)
    actual = physics.dark_matter_scale_radius(*inputs)
    assert actual == expected
    assert type(actual) is type(expected)


def test_thermal_boltzmann_constant_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.astro
assert callable(tdpy.astro.rounded_boltzmann_constant_j_per_k)
from darkinferno.physics import BOLTZMANN_CONSTANT, dark_matter_scale_radius
assert BOLTZMANN_CONSTANT == 1.38e-23 and type(BOLTZMANN_CONSTANT) is float
assert dark_matter_scale_radius(5500., 13000., 1.78e-24) > 0
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


class ScenarioTests(unittest.TestCase):
    def test_scenario_rejects_nonfinite_physical_fields(self):
        scenario = get_scenario("earth-inner-core")
        fields = (
            "radius_m", "mass_kg", "thermal_radius_m", "density_kg_m3",
            "conductivity_w_m_k", "heat_capacity_j_kg_k", "initial_temperature_k",
            "boundary_temperature_k", "phase_temperature_k", "latent_heat_j_kg",
            "diagnostic_radius_m",
        )
        for field in fields:
            for value in (math.nan, math.inf):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        replace(scenario, **{field: value})

    def test_scenario_rejects_nonfinite_element_properties(self):
        scenario = get_scenario("earth-inner-core")
        for field in ("mass_fraction", "atomic_mass"):
            for value in (math.nan, math.inf):
                with self.subTest(field=field, value=value):
                    element = replace(scenario.elements[0], **{field: value})
                    with self.assertRaisesRegex(ValueError, "finite"):
                        replace(scenario, elements=(element,) + scenario.elements[1:])

    def test_valid_scenarios_retain_their_fields_when_reconstructed(self):
        for name, scenario in SCENARIOS.items():
            with self.subTest(scenario=name):
                self.assertEqual(replace(scenario), scenario)

    def test_proxy_compositions_are_normalized(self):
        for scenario in SCENARIOS.values():
            total = sum(element.mass_fraction for element in scenario.elements)
            if scenario.body_name != "Earth":
                self.assertAlmostEqual(total, 1.0)
            self.assertLessEqual(scenario.thermal_radius_m, scenario.radius_m)
            self.assertLessEqual(
                scenario.diagnostic_radius_m,
                scenario.thermal_radius_m,
            )


class SteadyStateTests(unittest.TestCase):
    def test_finite_domain_responses_match_stable_integral(self):
        coefficient = 2.0 * math.sqrt(2.0 / math.pi)
        for ratio in (1e-104, 1e-12, 1e-9, 1e-6, 1e-3, 0.1, 1.0, 10.0):
            completeness, _ = scipy.integrate.quad(
                lambda coordinate: -math.expm1(-2.0 * ratio**2 * coordinate**2),
                0.0, 1.0, epsabs=1e-14,
            )
            with localcontext() as context:
                context.prec = 100
                response = float(
                    Decimal.from_float(coefficient) * Decimal.from_float(ratio)
                    * Decimal.from_float(completeness)
                )
            for function, expected in (
                (thermal_response_completeness, completeness),
                (dimensionless_central_response, response),
            ):
                with self.subTest(ratio=ratio, function=function.__name__):
                    actual = function(ratio)
                    self.assertGreaterEqual(actual, 0.0)
                    self.assertLessEqual(abs(actual - expected), max(1e-12 * expected, 2.0 * math.ulp(expected)))

    def test_finite_domain_responses_have_continuous_branch_and_limits(self):
        ratios = np.logspace(-104.0, 100.0, 100)
        completeness = np.array([thermal_response_completeness(ratio) for ratio in ratios])
        response = np.array([dimensionless_central_response(ratio) for ratio in ratios])
        self.assertTrue(np.all((completeness >= 0.0) & (completeness <= 1.0)))
        self.assertTrue(np.all(np.diff(completeness) >= 0.0))
        self.assertTrue(np.all(response >= 0.0))
        self.assertEqual(thermal_response_completeness(math.inf), 1.0)
        self.assertTrue(math.isinf(dimensionless_central_response(math.inf)))
        expected_completeness = 1.0 - math.sqrt(math.pi) * scipy.special.erf(math.sqrt(2.0)) / (2.0 * math.sqrt(2.0))
        expected_response = 2.0 * math.sqrt(2.0 / math.pi) * expected_completeness
        for ratio in (math.nextafter(1.0, 0.0), 1.0, math.nextafter(1.0, math.inf)):
            with self.subTest(ratio=ratio):
                self.assertAlmostEqual(thermal_response_completeness(ratio), expected_completeness, delta=2e-14)
                self.assertAlmostEqual(dimensionless_central_response(ratio), expected_response, delta=2e-14)

    def test_gaussian_enclosed_fraction_matches_scaled_integral(self):
        scale_radius = 2500.0  # [m]
        for ratio in (1e-104, 1e-12, 1e-9, 1e-6, 1e-3, 0.1, 1.0):
            radius = ratio * scale_radius  # [m]
            input_ratio = radius / scale_radius
            integral, _ = scipy.integrate.quad(
                lambda coordinate: coordinate**2 * math.exp(-2.0 * input_ratio**2 * coordinate**2),
                0.0, 1.0, epsabs=1e-14,
            )
            with localcontext() as context:
                context.prec = 100
                expected = float(
                    Decimal.from_float(8.0 * math.sqrt(2.0 / math.pi))
                    * Decimal.from_float(input_ratio)**3 * Decimal.from_float(integral)
                )
            with self.subTest(ratio=ratio):
                actual = gaussian_enclosed_fraction(radius, scale_radius)
                self.assertGreaterEqual(actual, 0.0)
                self.assertAlmostEqual(actual / expected, 1.0, delta=2e-12)

    def test_gaussian_enclosed_fraction_is_bounded_monotonic_and_normalized(self):
        ratios = np.logspace(-105.0, 3.0, 100)
        with np.errstate(all="raise"):
            fractions = np.array([gaussian_enclosed_fraction(ratio, 1.0) for ratio in ratios])
            self.assertEqual(gaussian_enclosed_fraction(0.0, 1.0), 0.0)
            self.assertEqual(gaussian_enclosed_fraction(1e308, 1e-308), 1.0)
            self.assertEqual(gaussian_enclosed_fraction(math.inf, 1.0), 1.0)
            self.assertEqual(gaussian_enclosed_fraction(1.0, math.inf), 0.0)
        self.assertTrue(np.all((fractions >= 0.0) & (fractions <= 1.0)))
        self.assertTrue(np.all(np.diff(fractions) >= 0.0))

    def test_gaussian_enclosed_fraction_preserves_float32_coordinates(self):
        radius = np.float32(1e-20)  # [m]
        scale_radius = np.float32(2500.0)  # [m]
        ratio = float(radius) / float(scale_radius)
        expected = 8.0 * math.sqrt(2.0 / math.pi) * ratio**3 / 3.0
        actual = gaussian_enclosed_fraction(radius, scale_radius)
        self.assertAlmostEqual(actual / expected, 1.0, delta=1e-13)

    def test_scale_radius_rejects_invalid_inputs_before_math(self):
        for position in range(3):
            for value in (math.nan, math.inf, np.ma.array(1.0, mask=True), 1.0 + 0j):
                parameters = [300.0, 1e4, 1e3 * GEV_IN_KG]  # [K, kg m^-3, kg]
                parameters[position] = value
                with self.subTest(position=position, value=value):
                    with patch("darkinferno.physics.math.frexp", side_effect=AssertionError("Invalid inputs reached binary scaling")):
                        with self.assertRaisesRegex(ValueError, "finite|unmasked real"):
                            dark_matter_scale_radius(*parameters)

    def test_scale_radius_matches_ordinary_scenario_formula(self):
        for scenario in SCENARIOS.values():
            for mass_gev in (1.0, 1e3, 1e8):  # [GeV]
                mass = mass_gev * GEV_IN_KG  # [kg]
                expected = math.sqrt(
                    3.0 * BOLTZMANN_CONSTANT * scenario.boundary_temperature_k
                    / (2.0 * math.pi * GRAVITATIONAL_CONSTANT * scenario.density_kg_m3 * mass)
                )  # [m]
                with self.subTest(scenario=scenario.name, mass_gev=mass_gev):
                    actual = dark_matter_scale_radius(scenario.boundary_temperature_k, scenario.density_kg_m3, mass)
                    self.assertAlmostEqual(actual / expected, 1.0, delta=1e-14)

    def test_scale_radius_retains_representable_extreme_values(self):
        cases = (
            (300.0, 1e200, 1e200),
            (300.0, 1e-200, 1e-200),
            (1e-308, 1.0, 1.0),
            (1e-300, 1e-100, 1e-100),
            (1e300, 1e-150, 1e-150),
        )  # [K, kg m^-3, kg]
        for temperature, density, mass in cases:
            with self.subTest(temperature=temperature, density=density, mass=mass):
                with localcontext() as context:
                    context.prec = 100
                    squared = (
                        Decimal(3) * Decimal.from_float(BOLTZMANN_CONSTANT)
                        * Decimal.from_float(temperature)
                        / (Decimal(2) * Decimal.from_float(math.pi)
                           * Decimal.from_float(GRAVITATIONAL_CONSTANT)
                           * Decimal.from_float(density) * Decimal.from_float(mass))
                    )
                    expected = float(squared.sqrt())  # [m]
                with np.errstate(all="raise"):
                    actual = dark_matter_scale_radius(temperature, density, mass)  # [m]
                self.assertAlmostEqual(actual / expected, 1.0, delta=2e-14)

    def test_scale_radius_handles_true_unrepresentable_limits(self):
        upper = dark_matter_scale_radius(1e308, 1e-308, 1e-308)  # [m]
        lower = dark_matter_scale_radius(np.finfo(float).smallest_subnormal, 1e308, 1e308)  # [m]
        self.assertTrue(math.isinf(upper))
        self.assertGreater(upper, 0.0)
        self.assertEqual(lower, 0.0)

    def test_scale_radius_preserves_real_scalar_inputs(self):
        for container in (float, np.float64, np.asarray, np.ma.array):
            values = [container(300.0), container(1e4), container(1e-24)]  # [K, kg m^-3, kg]
            original = [np.ma.getdata(value).copy() for value in values]
            expected = dark_matter_scale_radius(300.0, 1e4, 1e-24)  # [m]
            with self.subTest(container=container.__name__):
                self.assertEqual(dark_matter_scale_radius(*values), expected)
                for value, previous in zip(values, original):
                    np.testing.assert_array_equal(np.ma.getdata(value), previous)
                    self.assertFalse(np.ma.is_masked(value))

    def test_sampled_phase_radius_preserves_radius_temperature_pairs(self):
        radii = np.array([0.0, 5.0, 10.0])  # [m]
        temperatures = np.array([10.0, 5.0, 0.0])  # [K]
        for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
            with self.subTest(order=order):
                selected_radii = radii[order]
                selected_temperatures = temperatures[order]
                result = sampled_phase_radius(selected_radii, selected_temperatures, 4.0)
                self.assertAlmostEqual(result, 6.0)
                np.testing.assert_array_equal(selected_radii, radii[order])
                np.testing.assert_array_equal(selected_temperatures, temperatures[order])

    def test_sampled_phase_radius_handles_crossing_limits(self):
        self.assertEqual(sampled_phase_radius([], [], 4.0), 0.0)
        self.assertEqual(sampled_phase_radius([10.0, 0.0], [1.0, 2.0], 4.0), 0.0)
        self.assertEqual(sampled_phase_radius([10.0, 0.0], [5.0, 6.0], 4.0), 10.0)
        self.assertAlmostEqual(sampled_phase_radius([10.0, 0.0, 5.0], [0.0, 10.0, 5.0], 5.0), 5.0)

    def test_sampled_phase_radius_rejects_ambiguous_or_invalid_inputs(self):
        invalid = (
            ([0.0, 0.0], [1.0, 2.0], 1.0),
            ([-1.0, 1.0], [1.0, 2.0], 1.0),
            ([0.0, math.nan], [1.0, 2.0], 1.0),
            ([0.0, 1.0], [1.0, math.inf], 1.0),
            ([0.0, 1.0], [1.0], 1.0),
            ([[0.0, 1.0]], [[1.0, 2.0]], 1.0),
            ([0.0, 1.0], [1.0, 2.0], math.nan),
            (np.ma.array([0.0, 1.0], mask=[False, True]), [1.0, 2.0], 1.0),
            ([0.0, 1.0], np.ma.array([1.0, 2.0], mask=[True, False]), 1.0),
            (np.array([0.0, 1.0], dtype=complex), [1.0, 2.0], 1.0),
            ([0.0, 1.0], [1.0, 2.0], 1.0 + 0.0j),
        )
        for radii, temperatures, threshold in invalid:
            with self.subTest(radii=radii, temperatures=temperatures, threshold=threshold):
                with self.assertRaises(ValueError):
                    sampled_phase_radius(radii, temperatures, threshold)

    def test_conductivity_override_rejects_invalid_values(self):
        scenario = get_scenario("moon-inner-core")
        for conductivity in (0.0, -1.0, math.nan, math.inf, -math.inf):  # [W m^-1 K^-1]
            for solver, extra in ((solve_steady_state, {}), (steady_temperature_profile, {"radius_m": np.array([0.0])})):
                with self.subTest(conductivity=conductivity, solver=solver.__name__):
                    with self.assertRaisesRegex(ValueError, "conductivity must be finite and positive"):
                        solver(scenario, 1e3 * GEV_IN_KG, 1e8, conductivity_w_m_k=conductivity, **extra)

    def test_conductivity_override_preserves_defaults_and_valid_solutions(self):
        for name in ("earth-inner-core", "moon-inner-core", "mars-core-reference"):
            scenario = get_scenario(name)
            with self.subTest(scenario=name, conductivity=None):
                default = solve_steady_state(scenario, 1e3 * GEV_IN_KG, 1e8)
                explicit = solve_steady_state(scenario, 1e3 * GEV_IN_KG, 1e8, conductivity_w_m_k=None)
                self.assertEqual(default, explicit)
            for conductivity in (10.0, 1000.0):  # [W m^-1 K^-1]
                with self.subTest(scenario=name, conductivity=conductivity):
                    override = solve_steady_state(scenario, 1e3 * GEV_IN_KG, 1e8, conductivity_w_m_k=conductivity)
                    configured = replace(scenario, conductivity_w_m_k=conductivity)
                    expected = solve_steady_state(configured, 1e3 * GEV_IN_KG, 1e8)
                    self.assertEqual(override, expected)
                    radii = np.array([0.0, scenario.diagnostic_radius_m, scenario.thermal_radius_m])  # [m]
                    profile = steady_temperature_profile(scenario, 1e3 * GEV_IN_KG, 1e8, radii, conductivity_w_m_k=conductivity)
                    reference = steady_temperature_profile(configured, 1e3 * GEV_IN_KG, 1e8, radii)
                    self.assertEqual(profile.result, reference.result)
                    np.testing.assert_array_equal(profile.temperature_k, reference.temperature_k)
                    np.testing.assert_array_equal(profile.radius_m, reference.radius_m)

    def test_mars_reference_benchmarks(self):
        scenario = get_scenario("mars-core-reference")
        containment_mass_gev = containment_transition_mass(
            scenario.initial_temperature_k,
            scenario.density_kg_m3,
            scenario.thermal_radius_m,
        ) / GEV_IN_KG
        response_mass_gev = response_transition_mass(
            scenario.initial_temperature_k,
            scenario.density_kg_m3,
            scenario.thermal_radius_m,
        ) / GEV_IN_KG
        scale_radius = dark_matter_scale_radius(
            scenario.initial_temperature_k,
            scenario.density_kg_m3,
            1e3 * GEV_IN_KG,
        )
        radii = np.array([0.0, 0.3, 0.7]) * scenario.thermal_radius_m

        self.assertAlmostEqual(containment_mass_gev, 8.633119, places=6)
        self.assertAlmostEqual(response_mass_gev, 216.925740, places=6)
        self.assertAlmostEqual(
            radial_temperature_shape_ratio(scale_radius, *radii),
            9.522072,
            places=6,
        )

    def test_phase_radius_handles_none_partial_and_complete(self):
        temperature = lambda radius_m: 10.0 - radius_m

        self.assertEqual(phase_radius(temperature, 10.0, 11.0), 0.0)
        self.assertAlmostEqual(phase_radius(temperature, 10.0, 5.0), 5.0)
        self.assertEqual(phase_radius(temperature, 10.0, 0.0), 10.0)

    def test_steady_state_rejects_invalid_inputs_before_source_scale(self):
        scenario = get_scenario("moon-inner-core")
        mass = 1e3 * GEV_IN_KG  # [kg]
        invalid = (
            (mass, math.nan), (mass, math.inf), (mass, -1.0),
            (mass, np.ma.array(1e8, mask=True)), (mass, 1e8 + 0j),
            (0.0, 0.0), (-mass, 0.0), (math.nan, 0.0), (math.inf, 0.0),
            (np.ma.array(mass, mask=True), 0.0), (mass + 0j, 0.0),
        )  # [kg, W]
        for dark_matter_mass, heat_flow in invalid:
            for solver, extra in ((solve_steady_state, {}), (steady_temperature_profile, {"radius_m": np.array([0.0])})):
                with self.subTest(mass=dark_matter_mass, heat_flow=heat_flow, solver=solver.__name__):
                    with patch("darkinferno.physics.dark_matter_scale_radius", side_effect=AssertionError("Invalid inputs reached source-scale calculation")):
                        with self.assertRaisesRegex(ValueError, "heat flow|dark-matter mass|unmasked real"):
                            solver(scenario, dark_matter_mass, heat_flow, **extra)

    def test_steady_state_rejects_invalid_iteration_counts_before_source_scale(self):
        scenario = get_scenario("moon-inner-core")
        for iterations in (0, -1, 1.5, True, np.bool_(True), None, math.nan, math.inf):
            with self.subTest(iterations=iterations):
                with patch("darkinferno.physics.dark_matter_scale_radius", side_effect=AssertionError("Invalid iterations reached source-scale calculation")):
                    with self.assertRaisesRegex(ValueError, "iterations"):
                        solve_steady_state(scenario, 1e3 * GEV_IN_KG, 1e8, iterations=iterations)

    def test_steady_state_accepts_numpy_integer_iteration_counts(self):
        scenario = get_scenario("moon-inner-core")
        expected = solve_steady_state(scenario, 1e3 * GEV_IN_KG, 1e8, iterations=2)
        actual = solve_steady_state(scenario, 1e3 * GEV_IN_KG, 1e8, iterations=np.int64(2))
        self.assertEqual(actual, expected)
        self.assertIsInstance(actual.iterations, int)
        profile = steady_temperature_profile(
            scenario, 1e3 * GEV_IN_KG, 1e8, np.array([0.0]), iterations=np.int64(2),
        )
        self.assertEqual(profile.result, expected)
        self.assertIsInstance(profile.result.iterations, int)
        np.testing.assert_array_equal(profile.temperature_k, [expected.central_temperature_k])

    def test_zero_heating_returns_boundary_temperature(self):
        scenario = get_scenario("moon-inner-core")

        result = solve_steady_state(scenario, 1e3 * GEV_IN_KG, 0.0)

        self.assertEqual(result.central_temperature_k, scenario.boundary_temperature_k)
        self.assertEqual(
            result.diagnostic_temperature_k, scenario.boundary_temperature_k
        )
        self.assertEqual(result.phase_radius_m, 0.0)

    def test_profile_rejects_invalid_radii_before_solving(self):
        scenario = get_scenario("moon-inner-core")
        invalid_radii = (
            [math.nan], [math.inf], [-math.inf], [-1.0],
            [scenario.thermal_radius_m + 1.0], 0.0, np.zeros((1, 2)),
            np.ma.array([0.0, scenario.diagnostic_radius_m], mask=[True, False]),
            np.ma.masked_all(2), np.ma.masked,
            np.array([0.0 + 0.0j]), np.array([0.0 + 100.0j]), np.array([], dtype=complex),
        )
        for heat_flow in (0.0, 1e8):  # [W]
            for radius in invalid_radii:  # [m]
                with self.subTest(heat_flow=heat_flow, radius=radius):
                    with patch("darkinferno.physics.solve_steady_state", side_effect=AssertionError("Invalid radii reached solver")) as solver:
                        with self.assertRaisesRegex(ValueError, "radius_m"):
                            steady_temperature_profile(scenario, 1e3 * GEV_IN_KG, heat_flow, radius)
                        solver.assert_not_called()

    def test_profile_preserves_valid_radius_order_containers_and_empty_arrays(self):
        scenario = get_scenario("moon-inner-core")
        radii = np.array([scenario.thermal_radius_m, 0.0, scenario.diagnostic_radius_m])  # [m]
        reference = steady_temperature_profile(scenario, 1e3 * GEV_IN_KG, 1e8, radii)
        for values in (radii.tolist(), tuple(radii), radii, np.ma.asarray(radii)):
            with self.subTest(container=type(values).__name__):
                profile = steady_temperature_profile(scenario, 1e3 * GEV_IN_KG, 1e8, values)
                np.testing.assert_array_equal(profile.radius_m, radii)
                np.testing.assert_array_equal(profile.temperature_k, reference.temperature_k)
                self.assertEqual(profile.result, reference.result)
        empty = steady_temperature_profile(scenario, 1e3 * GEV_IN_KG, 1e8, np.array([]))
        self.assertEqual(empty.radius_m.shape, (0,))
        self.assertEqual(empty.temperature_k.shape, (0,))
        self.assertEqual(empty.result, reference.result)

    def test_profile_matches_steady_state_summary(self):
        scenario = get_scenario("moon-inner-core")
        radius = np.array(
            [0.0, scenario.diagnostic_radius_m, scenario.thermal_radius_m]
        )

        profile = steady_temperature_profile(
            scenario,
            1e3 * GEV_IN_KG,
            1e10,
            radius,
        )

        self.assertAlmostEqual(
            profile.temperature_k[0],
            profile.result.central_temperature_k,
        )
        self.assertAlmostEqual(
            profile.temperature_k[1],
            profile.result.diagnostic_temperature_k,
        )
        self.assertAlmostEqual(
            profile.temperature_k[-1],
            scenario.boundary_temperature_k,
        )

    def test_analytic_response_matches_fixed_source_profile(self):
        scenario = get_scenario("moon-inner-core")
        dark_matter_mass = 1e3 * GEV_IN_KG
        heat_flow = 1e9
        scale_radius = dark_matter_scale_radius(
            scenario.initial_temperature_k,
            scenario.density_kg_m3,
            dark_matter_mass,
        )
        profile = steady_temperature_profile(
            scenario,
            dark_matter_mass,
            heat_flow,
            np.array([0.0]),
            iterations=1,
        )
        expected_rise = heat_flow * central_temperature_response(
            scale_radius,
            scenario.conductivity_w_m_k,
            scenario.thermal_radius_m,
        )

        self.assertAlmostEqual(
            profile.temperature_k[0] - scenario.boundary_temperature_k,
            expected_rise,
        )

    def test_radial_shape_ratio_cancels_power_and_conductivity(self):
        scenario = get_scenario("moon-inner-core")
        dark_matter_mass = 1e3 * GEV_IN_KG
        radii = np.array([0.0, 0.3, 0.7]) * scenario.thermal_radius_m
        expected_ratios = []

        for heat_flow, conductivity in [(1e8, 10.0), (1e11, 1_000.0)]:
            profile = steady_temperature_profile(
                scenario,
                dark_matter_mass,
                heat_flow,
                radii,
                iterations=1,
                conductivity_w_m_k=conductivity,
            )
            temperatures = profile.temperature_k
            expected_ratios.append(
                (temperatures[0] - temperatures[1])
                / (temperatures[1] - temperatures[2])
            )

        scale_radius = dark_matter_scale_radius(
            scenario.boundary_temperature_k,
            scenario.density_kg_m3,
            dark_matter_mass,
        )
        shape_ratio = radial_temperature_shape_ratio(scale_radius, *radii)

        self.assertAlmostEqual(expected_ratios[0], shape_ratio)
        self.assertAlmostEqual(expected_ratios[1], shape_ratio)

    def test_fixed_source_margin_power_benchmarks(self):
        expected_power_gw = {
            "earth-inner-core": 95.74829,
            "moon-inner-core": 2.831743,
        }

        for scenario_name, benchmark_gw in expected_power_gw.items():
            scenario = get_scenario(scenario_name)
            scale_radius = dark_matter_scale_radius(
                scenario.initial_temperature_k,
                scenario.density_kg_m3,
                1e3 * GEV_IN_KG,
            )
            power_gw = (
                fixed_source_margin_power(
                    scenario.phase_temperature_k - scenario.boundary_temperature_k,
                    scale_radius,
                    scenario.conductivity_w_m_k,
                    scenario.thermal_radius_m,
                )
                / 1e9
            )

            self.assertAlmostEqual(power_gw, benchmark_gw, places=5)

    def test_diagnostic_temperature_power_reaches_target(self):
        scenario = get_scenario("earth-inner-core")
        dark_matter_mass_kg = 1e3 * GEV_IN_KG
        target_temperature_k = 10_000.0

        power_w = diagnostic_temperature_power(
            scenario,
            dark_matter_mass_kg,
            target_temperature_k,
        )
        result = solve_steady_state(scenario, dark_matter_mass_kg, power_w)

        self.assertAlmostEqual(
            result.diagnostic_temperature_k,
            target_temperature_k,
            places=6,
        )

    def test_paper_diagnostic_power_approaches_point_source_limit(self):
        scenario = get_scenario("earth-inner-core")
        target_temperature_k = 10_000.0
        radius_m = 400_000.0
        boundary_radius_m = 1_200_000.0
        conductivity_w_m_k = 100.0
        boundary_temperature_k = 5_500.0
        self.assertEqual(scenario.diagnostic_radius_m, radius_m)
        self.assertEqual(scenario.thermal_radius_m, boundary_radius_m)
        self.assertEqual(scenario.conductivity_w_m_k, conductivity_w_m_k)
        self.assertEqual(scenario.boundary_temperature_k, boundary_temperature_k)
        point_source_power = (
            4 * math.pi * conductivity_w_m_k * (target_temperature_k - boundary_temperature_k)
            / (1 / radius_m - 1 / boundary_radius_m)
        )
        power_w = diagnostic_temperature_power(scenario, 1e6 * GEV_IN_KG, target_temperature_k)
        self.assertAlmostEqual(power_w / point_source_power, 1.0, places=10)
        self.assertAlmostEqual(power_w / 1e12, 3.4, places=1)

    def test_dimensionless_response_matches_dimensional_response(self):
        scale_radius_m = 150_000.0
        conductivity_w_m_k = 100.0
        boundary_radius_m = 1_200_000.0
        dimensional_response = central_temperature_response(
            scale_radius_m, conductivity_w_m_k, boundary_radius_m
        )
        recovered_dimensionless_response = (
            4.0
            * math.pi
            * conductivity_w_m_k
            * boundary_radius_m
            * dimensional_response
        )

        self.assertAlmostEqual(
            recovered_dimensionless_response,
            dimensionless_central_response(boundary_radius_m / scale_radius_m),
        )

    def test_transition_mass_produces_requested_containment(self):
        for scenario in SCENARIOS.values():
            transition_mass = containment_transition_mass(
                scenario.initial_temperature_k,
                scenario.density_kg_m3,
                scenario.thermal_radius_m,
            )
            scale_radius = dark_matter_scale_radius(
                scenario.initial_temperature_k,
                scenario.density_kg_m3,
                transition_mass,
            )

            self.assertAlmostEqual(
                gaussian_enclosed_fraction(
                    scenario.thermal_radius_m,
                    scale_radius,
                ),
                0.9,
            )

    def test_containment_does_not_imply_response_completeness(self):
        containment_boundary = scipy.optimize.brentq(
            lambda ratio: gaussian_enclosed_fraction(ratio, 1.0) - 0.9,
            0.1,
            5.0,
        )

        self.assertAlmostEqual(containment_boundary, 1.250139, places=6)
        self.assertAlmostEqual(
            thermal_response_completeness(containment_boundary),
            0.504951,
            places=6,
        )

    def test_response_transition_mass_produces_requested_completeness(self):
        for scenario in SCENARIOS.values():
            transition_mass = response_transition_mass(
                scenario.initial_temperature_k,
                scenario.density_kg_m3,
                scenario.thermal_radius_m,
            )
            scale_radius = dark_matter_scale_radius(
                scenario.initial_temperature_k,
                scenario.density_kg_m3,
                transition_mass,
            )
            ratio = scenario.thermal_radius_m / scale_radius

            self.assertAlmostEqual(ratio, 6.266571, places=6)
            self.assertAlmostEqual(thermal_response_completeness(ratio), 0.9)

    def test_lunar_melting_temperature_exceeds_reference_temperature(self):
        scenario = get_scenario("moon-inner-core")
        self.assertGreater(scenario.phase_temperature_k, scenario.initial_temperature_k)

    def test_volumetric_heating_integrates_to_input_power(self):
        scenario = get_scenario("moon-inner-core")
        dark_matter_mass = 1e3 * GEV_IN_KG
        heat_flow = 1e10
        scale_radius = dark_matter_scale_radius(
            scenario.initial_temperature_k,
            scenario.density_kg_m3,
            dark_matter_mass,
        )

        integrated_power = scipy.integrate.quad(
            lambda radius_m: float(
                volumetric_heating(
                    np.array(radius_m),
                    scenario.initial_temperature_k,
                    scenario,
                    dark_matter_mass,
                    heat_flow,
                )
            )
            * 4.0
            * math.pi
            * radius_m**2,
            0.0,
            8.0 * scale_radius,
        )[0]

        self.assertAlmostEqual(integrated_power / heat_flow, 1.0, places=8)


class TimeEvolutionTests(unittest.TestCase):
    def test_zero_source_is_invariant_and_heating_raises_center(self):
        scenario = get_scenario("moon-inner-core")
        arguments = {
            "scenario": scenario,
            "dark_matter_mass_kg": 1e3 * GEV_IN_KG,
            "initial_temperature_k": scenario.initial_temperature_k,
            "conductivity_w_m_k": scenario.conductivity_w_m_k,
            "end_time_years": 1e6,
            "time_step_years": 1e5,
            "radial_cells": 60,
            "sample_every": 1,
        }

        zero = evolve_temperature(heat_flow_w=0.0, **arguments)
        heated = evolve_temperature(heat_flow_w=1e10, **arguments)

        self.assertTrue(
            all(
                math.isclose(
                    temperature,
                    scenario.initial_temperature_k,
                    abs_tol=1e-9,
                )
                for temperature in zero.diagnostic_temperatures_k
            )
        )
        self.assertGreater(
            heated.final_central_temperature_k,
            zero.final_central_temperature_k,
        )


if __name__ == "__main__":
    unittest.main()
