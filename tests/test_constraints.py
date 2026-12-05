import builtins
import math
import unittest
from unittest.mock import patch

import numpy as np
import pytest
from gordion.capture import CaptureModel

from darkinferno.capture import gordion_capture_rate_s
from darkinferno.constraints import (
    ParticleHeatingModel,
    annihilation_cross_section_for_equilibrium_cm3_s,
    annihilation_equilibrium_fraction,
    cross_section_boundary_cm2,
    earth_core_drift_ceiling_cm2,
    effective_annihilation_volume_cm3,
    logarithmic_capture_slope,
    minimum_deposition_efficiency,
    particle_heating_point,
)
from darkinferno.physics import GEV_IN_JOULE
from darkinferno.scenarios import EARTH_ELEMENTS, earth_elements_with_iron_fraction, get_scenario


def test_earth_age_uses_julian_year_in_original_order():
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import darkinferno.constraints as constraints
    from tdpy.astro import days_per_julian_year, seconds_per_day
    from tdpy.verbosity import print

    source = Path(constraints.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'EARTH_AGE_S'
                              for target in node.targets))
    assert constraints.days_per_julian_year is days_per_julian_year
    assert constraints.seconds_per_day is seconds_per_day
    shared = Mock(wraps=days_per_julian_year)
    shared_seconds = Mock(wraps=seconds_per_day)
    namespace = {'days_per_julian_year': shared, 'seconds_per_day': shared_seconds}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = 4.54e9 * 365.25 * 24.0 * 3600.0
    assert namespace['EARTH_AGE_S'] == constraints.EARTH_AGE_S == expected
    assert type(namespace['EARTH_AGE_S']) is type(expected)
    assert ParticleHeatingModel().system_age_s == expected
    shared.assert_called_once_with()
    shared_seconds.assert_called_once_with()


def test_earth_age_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.days_per_julian_year)
from darkinferno.constraints import EARTH_AGE_S, ParticleHeatingModel
expected = 4.54e9 * 365.25 * 24.0 * 3600.0
assert EARTH_AGE_S == ParticleHeatingModel().system_age_s == expected
assert type(EARTH_AGE_S) is type(expected)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_boundary_fallback_uses_shared_midpoint_without_changing_result():
    from unittest.mock import Mock
    import darkinferno.constraints as constraints
    from tdpy.numerics import arithmetic_midpoint

    scenario = get_scenario('earth-inner-core')
    model = ParticleHeatingModel(annihilation_cross_section_cm3_s=1e-20)
    args = (scenario, 10.0, scenario.radius_m, 1e12, model)
    options = {'capture_rate_function': linear_capture_rate}
    assert constraints.arithmetic_midpoint is arithmetic_midpoint
    with patch.object(constraints.scipy.optimize, 'brentq', side_effect=lambda function, lower, upper, xtol: lower):
        with patch.object(constraints, 'arithmetic_midpoint', lambda lower, upper: .5 * (lower + upper)):
            expected = constraints.cross_section_boundary_cm2(*args, **options)
        shared = Mock(wraps=arithmetic_midpoint)
        with patch.object(constraints, 'arithmetic_midpoint', shared):
            actual = constraints.cross_section_boundary_cm2(*args, **options)
    assert actual == expected
    assert type(actual) is type(expected)
    assert shared.call_count == 80
    for call in shared.call_args_list:
        lower, upper = call.args
        assert arithmetic_midpoint(lower, upper) == .5 * (lower + upper)


def test_boundary_midpoint_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.arithmetic_midpoint)
import sys
from pathlib import Path
sys.path.insert(0, str(Path('examples').resolve()))
from darkinferno.constraints import arithmetic_midpoint
from plot_comparison import arithmetic_midpoint as plot_midpoint
assert arithmetic_midpoint(-40., -39.) == -39.5
assert type(arithmetic_midpoint(-40., -39.)) is float
assert plot_midpoint(1., 3.) == 2.
assert type(plot_midpoint(1., 3.)) is float
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def linear_capture_rate(
    scenario,
    dark_matter_mass_gev,
    cross_section_cm2,
    halo_density_gev_cm3,
    halo_speed_m_s,
):
    del scenario, dark_matter_mass_gev, halo_density_gev_cm3, halo_speed_m_s
    return 1e25 * cross_section_cm2 / 1e-36


@pytest.mark.parametrize('capture_rate', [0.0, 1e20])
@pytest.mark.parametrize('field,value', [
    ('scale_radius_m', -1.0), ('scale_radius_m', 0.0),
    ('scale_radius_m', float('nan')), ('scale_radius_m', float('inf')),
    ('annihilation_cross_section_cm3_s', 0.0),
    ('annihilation_cross_section_cm3_s', float('nan')),
    ('annihilation_cross_section_cm3_s', float('inf')),
    ('system_age_s', 0.0), ('system_age_s', float('nan')), ('system_age_s', float('inf')),
])
def test_equilibrium_rejects_invalid_physical_inputs_even_at_zero_capture(capture_rate, field, value):
    arguments = dict(capture_rate_s=capture_rate, scale_radius_m=1e5,
                     annihilation_cross_section_cm3_s=1e-26, system_age_s=1e12)
    arguments[field] = value
    with pytest.raises(ValueError):
        annihilation_equilibrium_fraction(**arguments)


@pytest.mark.parametrize('capture_rate', [0.0, 1e10, 1e20, 1e30])
def test_equilibrium_preserves_valid_formula(capture_rate):
    radius, cross_section, age = 1e5, 1e-26, 1e12
    if capture_rate == 0:
        expected = 0.0
    else:
        coefficient = cross_section / effective_annihilation_volume_cm3(radius)
        expected = math.tanh(age * math.sqrt(capture_rate * coefficient)) ** 2
    assert annihilation_equilibrium_fraction(capture_rate, radius, cross_section, age) == expected


def test_boundary_search_continues_through_zero_capture():
    scenario = get_scenario('earth-inner-core')
    model = ParticleHeatingModel(annihilation_cross_section_cm3_s=1e-20)

    def zero_then_linear(scenario, mass, cross_section, density, speed):
        if cross_section < 1e-40:
            return 0.0
        return linear_capture_rate(scenario, mass, cross_section, density, speed)

    expected = cross_section_boundary_cm2(scenario, 10.0, scenario.radius_m, 1e12, model,
                                          capture_rate_function=linear_capture_rate)
    actual = cross_section_boundary_cm2(scenario, 10.0, scenario.radius_m, 1e12, model,
                                        capture_rate_function=zero_then_linear)
    assert actual == pytest.approx(expected, rel=1e-8)


def test_boundary_search_handles_zero_to_positive_jump():
    scenario = get_scenario('earth-inner-core')
    model = ParticleHeatingModel(annihilation_cross_section_cm3_s=1e-20)
    transition = 1e-36

    def step_capture(scenario, mass, cross_section, density, speed):
        return 0.0 if cross_section < transition else 1e25

    result = cross_section_boundary_cm2(scenario, 10.0, scenario.radius_m, 1e15, model,
                                        log10_cross_section_bounds=(-40.0, -32.0),
                                        capture_rate_function=step_capture)
    assert result >= transition
    assert result == pytest.approx(transition, rel=1e-7)


def test_boundary_search_reports_zero_capture_without_crossing():
    scenario = get_scenario('earth-inner-core')
    with pytest.raises(ValueError, match='does not reach'):
        cross_section_boundary_cm2(scenario, 10.0, scenario.radius_m, 1e12,
                                   capture_rate_function=lambda *args: 0.0)


@pytest.mark.parametrize('lower_power,upper_power,ceiling', [
    (1e-300, 1e200, 1e100),
    (1e-200, 1e300, 1e-100),
])
@pytest.mark.parametrize('scalar_type', [float, np.float64])
def test_boundary_search_handles_extreme_finite_power_ratios(monkeypatch, lower_power, upper_power, ceiling, scalar_type):
    from types import SimpleNamespace
    import darkinferno.constraints as constraints

    transition = 1e-36
    monkeypatch.setattr(constraints, 'particle_heating_point',
                        lambda scenario, mass, cross_section, *args: SimpleNamespace(
                            boundary_power_w=scalar_type(lower_power if cross_section < transition else upper_power)))
    with np.errstate(all='raise'):
        result = cross_section_boundary_cm2(None, 10.0, 1.0, scalar_type(ceiling),
                                            log10_cross_section_bounds=(-40.0, -32.0))
    assert result >= transition
    assert result == pytest.approx(transition, rel=1e-7)


@pytest.mark.parametrize('power', [-1.0, float('nan'), float('inf')])
def test_boundary_search_rejects_invalid_computed_power(monkeypatch, power):
    from types import SimpleNamespace
    import darkinferno.constraints as constraints

    monkeypatch.setattr(constraints, 'particle_heating_point',
                        lambda *args: SimpleNamespace(boundary_power_w=power))
    with pytest.raises(ValueError, match='boundary power must be finite and non-negative'):
        cross_section_boundary_cm2(None, 10.0, 1.0, 1e12)


@pytest.mark.parametrize('ceiling', [0.0, -1.0, float('nan'), float('inf')])
def test_boundary_search_rejects_invalid_ceiling_before_capture(ceiling):
    scenario = get_scenario('earth-inner-core')
    with pytest.raises(ValueError, match='finite and positive'):
        cross_section_boundary_cm2(scenario, 10.0, scenario.radius_m, ceiling,
                                   capture_rate_function=lambda *args: pytest.fail('Capture was called'))


class ParticleConstraintTests(unittest.TestCase):
    def setUp(self):
        self.scenario = get_scenario("earth-inner-core")
        self.equilibrium_model = ParticleHeatingModel(
            annihilation_cross_section_cm3_s=1e-20
        )

    def test_gaussian_effective_volume(self):
        scale_radius_m = 1000.0
        self.assertAlmostEqual(
            effective_annihilation_volume_cm3(scale_radius_m),
            (2.0 * math.pi) ** 1.5 * (100.0 * scale_radius_m) ** 3,
        )

    def test_gordion_capture_rate_uses_scenario_composition_without_asteria(self):
        mass_gev = 10.0
        cross_section_cm2 = 1e-36
        expected_rate = CaptureModel(self.scenario.capture_composition).calculate(
            self.scenario.radius_m,
            self.scenario.mass_kg,
            0.4,
            270_000.0,
            mass_gev,
            cross_section_cm2,
            0.94,
            scale_from_nucleon=True,
        ).rate_per_second
        original_import = builtins.__import__

        def import_without_asteria(name, *args, **kwargs):
            if name.split(".", maxsplit=1)[0].lower() == "asteria":
                raise AssertionError("DarkInferno must not import Asteria.")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_asteria):
            actual_rate = gordion_capture_rate_s(
                self.scenario,
                mass_gev,
                cross_section_cm2,
            )

        self.assertEqual(actual_rate, expected_rate)

    def test_gordion_capture_uses_shared_nucleon_default(self):
        from inspect import signature
        from types import SimpleNamespace
        from unittest.mock import Mock
        import darkinferno.capture as capture

        calculate = Mock(return_value=SimpleNamespace(rate_per_second=42.0))
        with patch.object(capture, '_capture_model', return_value=SimpleNamespace(calculate=calculate)):
            actual = capture.gordion_capture_rate_s(self.scenario, 10.0, 1e-36)
        self.assertEqual(actual, 42.0)
        calculate.assert_called_once()
        bound = signature(CaptureModel.calculate).bind(None, *calculate.call_args.args, **calculate.call_args.kwargs)
        bound.apply_defaults()
        self.assertEqual(bound.arguments['nucleon_mass_gev'], 0.94)
        self.assertIs(bound.arguments['scale_from_nucleon'], True)
        self.assertNotIn('nucleon_mass_gev', calculate.call_args.kwargs)

    def test_equilibrium_fraction_has_correct_limits(self):
        self.assertEqual(annihilation_equilibrium_fraction(0.0, 1e5), 0.0)
        self.assertAlmostEqual(
            annihilation_equilibrium_fraction(1e30, 1e5), 1.0
        )

    def test_required_annihilation_cross_section_inverts_equilibrium(self):
        capture_rate_s = 1e20
        scale_radius_m = 1e5
        target_fraction = 0.9
        annihilation_cross_section = (
            annihilation_cross_section_for_equilibrium_cm3_s(
                capture_rate_s,
                scale_radius_m,
                target_fraction,
            )
        )

        self.assertAlmostEqual(
            annihilation_equilibrium_fraction(
                capture_rate_s,
                scale_radius_m,
                annihilation_cross_section,
            ),
            target_fraction,
        )

    def test_minimum_deposition_efficiency_reaches_ceiling(self):
        efficiency = minimum_deposition_efficiency(
            capture_rate_s=1e25,
            dark_matter_mass_gev=10.0,
            enclosed_fraction=0.5,
            power_ceiling_w=1e12,
            equilibrium_fraction=0.8,
        )
        recovered_power_w = (
            efficiency * 1e25 * 10.0 * GEV_IN_JOULE * 0.5 * 0.8
        )

        self.assertAlmostEqual(recovered_power_w / 1e12, 1.0)

    def test_equilibrium_limit_recovers_capture_power(self):
        mass_gev = 10.0
        point = particle_heating_point(
            self.scenario,
            mass_gev,
            1e-36,
            self.scenario.radius_m,
            self.equilibrium_model,
            linear_capture_rate,
        )

        self.assertAlmostEqual(point.equilibrium_fraction, 1.0)
        self.assertAlmostEqual(point.enclosed_fraction, 1.0)
        self.assertAlmostEqual(point.deposited_power_w, 1e25 * mass_gev * GEV_IN_JOULE)
        self.assertTrue(point.evaporation_safe)

    def test_deposition_efficiency_scales_power(self):
        full = particle_heating_point(
            self.scenario,
            10.0,
            1e-36,
            self.scenario.radius_m,
            self.equilibrium_model,
            linear_capture_rate,
        )
        half = particle_heating_point(
            self.scenario,
            10.0,
            1e-36,
            self.scenario.radius_m,
            ParticleHeatingModel(
                annihilation_cross_section_cm3_s=1e-20,
                deposition_efficiency=0.5,
            ),
            linear_capture_rate,
        )
        self.assertAlmostEqual(half.deposited_power_w, 0.5 * full.deposited_power_w)

    def test_cross_section_boundary_reaches_ceiling(self):
        ceiling_w = 1e12
        cross_section_cm2 = cross_section_boundary_cm2(
            self.scenario,
            10.0,
            self.scenario.radius_m,
            ceiling_w,
            self.equilibrium_model,
            capture_rate_function=linear_capture_rate,
        )
        point = particle_heating_point(
            self.scenario,
            10.0,
            cross_section_cm2,
            self.scenario.radius_m,
            self.equilibrium_model,
            linear_capture_rate,
        )
        self.assertAlmostEqual(point.boundary_power_w / ceiling_w, 1.0, places=7)

    def test_discontinuous_capture_boundary_returns_first_excluded_cross_section(self):
        transition_cross_section = 1e-36

        def step_capture_rate(
            scenario,
            dark_matter_mass_gev,
            cross_section_cm2,
            halo_density_gev_cm3,
            halo_speed_m_s,
        ):
            del scenario, dark_matter_mass_gev, halo_density_gev_cm3, halo_speed_m_s
            return 1e25 if cross_section_cm2 >= transition_cross_section else 1e23

        ceiling_w = 1e15
        cross_section_cm2 = cross_section_boundary_cm2(
            self.scenario,
            10.0,
            self.scenario.radius_m,
            ceiling_w,
            self.equilibrium_model,
            log10_cross_section_bounds=(-40.0, -32.0),
            capture_rate_function=step_capture_rate,
        )
        point = particle_heating_point(
            self.scenario,
            10.0,
            cross_section_cm2,
            self.scenario.radius_m,
            self.equilibrium_model,
            step_capture_rate,
        )

        self.assertGreaterEqual(point.boundary_power_w, ceiling_w)
        self.assertAlmostEqual(cross_section_cm2 / transition_cross_section, 1.0, places=7)

    def test_logarithmic_capture_slope_recovers_linear_scaling(self):
        slope = logarithmic_capture_slope(
            self.scenario,
            10.0,
            1e-36,
            self.equilibrium_model,
            capture_rate_function=linear_capture_rate,
        )

        self.assertAlmostEqual(slope, 1.0)

    def test_evaporation_mask_is_conservative(self):
        point = particle_heating_point(
            self.scenario,
            4.9,
            1e-36,
            self.scenario.radius_m,
            self.equilibrium_model,
            linear_capture_rate,
        )
        self.assertFalse(point.evaporation_safe)

    def test_drift_ceiling_has_published_high_mass_limit(self):
        mass_gev = 1e8
        coefficient = earth_core_drift_ceiling_cm2(mass_gev) / mass_gev
        self.assertEqual(coefficient, 2.5e-23)

    def test_earth_iron_proxy_preserves_represented_mass(self):
        elements = earth_elements_with_iron_fraction(0.27)

        self.assertAlmostEqual(elements[0].mass_fraction, 0.27)
        self.assertAlmostEqual(
            sum(element.mass_fraction for element in elements),
            sum(element.mass_fraction for element in EARTH_ELEMENTS),
        )


if __name__ == "__main__":
    unittest.main()