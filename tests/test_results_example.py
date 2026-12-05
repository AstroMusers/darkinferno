import importlib.util
import hashlib
import json
from pathlib import Path

import pytest


EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "reproduce_cappiello_daylan_2025.py"
SPECIFICATION = importlib.util.spec_from_file_location(
    "darkinferno_full_results_example", EXAMPLE_PATH
)
example = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(example)


@pytest.mark.parametrize('scenario_name', ['earth-inner-core', 'moon-inner-core'])
def test_intermediate_plots_preserve_latent_heat_curves(tmp_path, monkeypatch, scenario_name):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    import numpy as np
    from darkinferno.physics import latent_heat_capacity
    from darkinferno.scenarios import get_scenario

    script = EXAMPLE_PATH.with_name('plot_intermediates.py')
    monkeypatch.syspath_prepend(str(script.parent))
    specification = importlib.util.spec_from_file_location('darkinferno_intermediates_test', script)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    assert module.latent_heat_capacity is latent_heat_capacity
    monkeypatch.setattr(module, 'figure_already_exists', lambda directory, stem, extension:
                        not stem.startswith(('04_', '08_')))
    figures = []
    monkeypatch.setattr(module, 'finish_plot', lambda figure, *args, **kwargs: figures.append(figure))
    scenario = get_scenario(scenario_name)
    colors = module.EARTH_COLORS if scenario.body_name == 'Earth' else module.MOON_COLORS
    arguments = (scenario, 1e9, 'power', colors, tmp_path, 'png', 0)
    def original(temperature, latent_heat, phase_temperature, width, *, use_numpy_sqrt):
        assert use_numpy_sqrt is True
        return latent_heat / (np.sqrt(2.0 * np.pi) * width) * np.exp(
            -((temperature - phase_temperature)**2) / (2.0 * width**2))
    try:
        monkeypatch.setattr(module, 'latent_heat_capacity', original)
        module.plot_intermediates(*arguments)
        expected = [[(line.get_xdata().copy(), line.get_ydata().copy()) for line in figure.axes[0].lines]
                    for figure in figures]
        for figure in figures:
            plt.close(figure)
        figures.clear()
        shared = Mock(wraps=latent_heat_capacity)
        monkeypatch.setattr(module, 'latent_heat_capacity', shared)
        module.plot_intermediates(*arguments)
        assert len(figures) == len(expected) == 2
        for figure, original_lines in zip(figures, expected):
            assert len(figure.axes[0].lines) == len(original_lines)
            for line, (xdata, ydata) in zip(figure.axes[0].lines, original_lines):
                np.testing.assert_array_equal(line.get_xdata(), xdata)
                np.testing.assert_array_equal(line.get_ydata(), ydata)
        assert shared.call_count == 2
        assert all(call.kwargs == {'use_numpy_sqrt': True} for call in shared.call_args_list)
    finally:
        for figure in figures:
            plt.close(figure)


def test_comparison_heat_flow_plot_preserves_midpoints_and_errors(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    import numpy as np
    from tdpy.numerics import arithmetic_midpoint

    script = EXAMPLE_PATH.with_name('plot_comparison.py')
    monkeypatch.syspath_prepend(str(script.parent))
    specification = importlib.util.spec_from_file_location('darkinferno_comparison_test', script)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    assert module.arithmetic_midpoint is arithmetic_midpoint
    options = SimpleNamespace(output_dir=tmp_path, typefileplot='png', typeverb=0, typeplotback='white')
    monkeypatch.setattr(module, 'parse_plot_args', lambda *args: options)
    monkeypatch.setattr(module, 'configure_plotting', lambda *args: None)
    monkeypatch.setattr(module, 'figure_already_exists', lambda directory, stem, extension:
                        not stem.startswith('06_'))
    figures = []
    monkeypatch.setattr(module, 'finish_plot', lambda figure, *args, **kwargs: figures.append(figure))

    def plotted_data(figure):
        return [(container.lines[0].get_ydata().copy(),
                 tuple(segment.copy() for collection in container.lines[2] for segment in collection.get_segments()))
                for container in figure.axes[0].containers]

    try:
        monkeypatch.setattr(module, 'arithmetic_midpoint', lambda lower, upper: .5 * (lower + upper))
        module.main()
        assert len(figures) == 1
        expected = plotted_data(figures[0])
        plt.close(figures.pop())
        shared = Mock(wraps=arithmetic_midpoint)
        monkeypatch.setattr(module, 'arithmetic_midpoint', shared)
        module.main()
        assert len(figures) == 1 and shared.call_count == 3
        actual = plotted_data(figures[0])
        assert len(actual) == len(expected) == 3
        for (observed_y, observed_segments), (reference_y, reference_segments) in zip(actual, expected):
            np.testing.assert_array_equal(observed_y, reference_y)
            for observed, reference in zip(observed_segments, reference_segments):
                np.testing.assert_array_equal(observed, reference)
    finally:
        for figure in figures:
            plt.close(figure)


def test_source_hashes_reuse_shared_reader_with_original_labels(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock
    import darkinferno.physics as physics
    import gordion
    from tdpy.serialization import file_sha256

    paths = {
        'darkinferno/physics.py': tmp_path / 'darkinferno/physics.py',
        'gordion/__init__.py': tmp_path / 'gordion/__init__.py',
        'examples/result.py': tmp_path / 'project/examples/result.py',
    }
    for label, file_path in paths.items():
        file_path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Writing to {file_path}...')
        file_path.write_bytes(label.encode())
    monkeypatch.setattr(physics, '__file__', str(paths['darkinferno/physics.py']))
    monkeypatch.setattr(gordion, '__file__', str(paths['gordion/__init__.py']))
    monkeypatch.setattr(example, 'REPOSITORY_ROOT', tmp_path / 'project')
    monkeypatch.setenv('TDPY_VERBOSITY', '1')
    assert example.file_sha256 is file_sha256
    shared = Mock(wraps=file_sha256)
    monkeypatch.setattr(example, 'file_sha256', shared)
    capsys.readouterr()
    actual = example.source_hashes()
    narration = capsys.readouterr().out
    assert actual == {label: hashlib.sha256(label.encode()).hexdigest() for label in paths}
    assert narration.splitlines() == [f'Reading from {label}...' for label in paths]
    assert shared.call_count == len(paths)
    for call, (label, file_path) in zip(shared.call_args_list, paths.items()):
        assert call.args == (file_path,)
        assert call.kwargs == {'display_path': label}


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
def test_full_results_example_runs_all_analysis_scripts(tmp_path, monkeypatch, typeplotback):
    from unittest.mock import Mock
    from tdpy.paths import utc_microsecond_timestamp
    from tdpy.serialization import file_sha256

    assert example.utc_microsecond_timestamp is utc_microsecond_timestamp
    shared_time = Mock(return_value="20261124_120102_000003")
    monkeypatch.setattr(example, "utc_microsecond_timestamp", shared_time)
    assert example.file_sha256 is file_sha256
    shared_hash = Mock(wraps=file_sha256)
    monkeypatch.setattr(example, "file_sha256", shared_hash)
    calls = []

    def record_run(command, **options):
        calls.append((command, options))
        staging = Path(command[command.index("--output-dir") + 1])
        (staging / f"{Path(command[1]).stem}.pdf").write_bytes(b"test output")

    monkeypatch.setattr(example.subprocess, "run", record_run)
    output_dir = tmp_path / "paper_results"

    returned_path = example.run_results(output_dir, typefileplot="pdf", typeverb=0, typevisuback=typeplotback)

    assert returned_path == output_dir
    shared_time.assert_called_once_with()
    assert (output_dir / "cappiello_daylan_2025_20261124_120102_000003.json").is_file()
    assert tuple(Path(command[1]).name for command, _ in calls) == example.RESULT_SCRIPTS
    assert all(options["check"] for _, options in calls)
    assert all(options["cwd"] == example.REPOSITORY_ROOT for _, options in calls)
    assert all(command[command.index("--output-dir") + 1] != str(output_dir) for command, _ in calls)
    assert all(command[command.index("--typefileplot") + 1] == "pdf" for command, _ in calls)
    assert all(command[command.index("--typeverb") + 1] == "0" for command, _ in calls)
    assert all(command[command.index("--typeplotback") + 1] == typeplotback for command, _ in calls)
    for index, script_name in enumerate(example.RESULT_SCRIPTS):
        product_name = f'{Path(script_name).stem}.pdf'
        product_calls = [call for call in shared_hash.call_args_list
                         if call.args[0].name == product_name and not call.kwargs]
        assert len(product_calls) == 2 * (len(example.RESULT_SCRIPTS) - index)
    manifest = json.loads(next(output_dir.glob("*.json")).read_text())
    assert len(manifest["outputs"]) == len(example.RESULT_SCRIPTS)
    assert any(name.startswith("gordion/") for name in manifest["source_sha256"])
    for filename, digest in manifest["outputs"].items():
        assert hashlib.sha256((output_dir / filename).read_bytes()).hexdigest() == digest


def test_results_theme_alias_and_conflicts(tmp_path):
    assert example.parse_arguments(['--typevisuback', 'dark']).typeplotback == 'dark'
    assert example.parse_arguments(['--typeplotback', 'dark']).typeplotback == 'dark'
    with pytest.raises(ValueError, match='must agree'):
        example.run_results(tmp_path, typeplotback='white', typevisuback='dark')
    assert not list(tmp_path.iterdir())


def test_results_failure_preserves_public_outputs(tmp_path, monkeypatch):
    old = tmp_path / "earlier.png"
    old.write_bytes(b"earlier result")
    calls = []

    def fail_during_results(command, **options):
        calls.append(command)
        if len(calls) == 2:
            raise example.subprocess.CalledProcessError(1, command)
        staging = Path(command[command.index("--output-dir") + 1])
        (staging / "partial.png").write_bytes(b"new partial result")

    monkeypatch.setattr(example.subprocess, "run", fail_during_results)
    with pytest.raises(example.subprocess.CalledProcessError):
        example.run_results(tmp_path)
    assert list(tmp_path.iterdir()) == [old]
    assert old.read_bytes() == b"earlier result"


@pytest.mark.parametrize('invalid_output', ['overwrite', 'delete', 'directory_only'])
def test_results_reject_changed_or_absent_staged_products(tmp_path, monkeypatch, invalid_output):
    old = tmp_path / 'earlier.png'
    old.write_bytes(b'earlier result')
    calls = []

    def write_result(command, **options):
        calls.append(command)
        staging = Path(command[command.index('--output-dir') + 1])
        if invalid_output == 'directory_only':
            (staging / Path(command[1]).stem).mkdir()
            return
        if len(calls) == 2:
            earlier = staging / 'plot_earth.png'
            if invalid_output == 'overwrite':
                earlier.write_bytes(b'replaced scientific result')
            else:
                earlier.unlink()
        (staging / f'{Path(command[1]).stem}.png').write_bytes(b'new result')

    monkeypatch.setattr(example.subprocess, 'run', write_result)
    with pytest.raises(RuntimeError, match='earlier staged|no new result files'):
        example.run_results(tmp_path)
    assert list(tmp_path.iterdir()) == [old]
    assert old.read_bytes() == b'earlier result'


def test_results_timestamp_collision_rejected_before_running(tmp_path, monkeypatch):
    manifest = tmp_path / "cappiello_daylan_2025_20261025_220000.json"
    manifest.write_text("earlier manifest")
    monkeypatch.setattr(example.subprocess, "run", lambda *args, **kwargs: pytest.fail("Existing run"))
    with pytest.raises(FileExistsError):
        example.run_results(tmp_path, time_tag="20261025_220000")
    assert manifest.read_text() == "earlier manifest"


def test_results_source_change_prevents_publication(tmp_path, monkeypatch):
    hashes = iter([{"thermal.py": "before"}, {"thermal.py": "after"}])
    monkeypatch.setattr(example, "source_hashes", lambda: next(hashes))

    def write_result(command, **options):
        staging = Path(command[command.index("--output-dir") + 1])
        (staging / f"{Path(command[1]).stem}.png").write_bytes(b"staged output")

    monkeypatch.setattr(example.subprocess, "run", write_result)
    with pytest.raises(RuntimeError, match="source changed"):
        example.run_results(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
def test_example_plot_helpers_render_requested_theme(tmp_path, typeplotback):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from PIL import Image
    from tdpy.plotting import plot_background_colors, plot_style

    specification = importlib.util.spec_from_file_location(
        'darkinferno_plot_helpers', EXAMPLE_PATH.with_name('_plotting.py')
    )
    plotting = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(plotting)
    background, foreground = plot_background_colors(typeplotback)
    with plot_style('white'):
        plotting.configure_plotting(typeplotback)
        figure, axis = plotting.single_plot()
        FigureCanvasAgg(figure)
        axis.plot([0, 1], [1, 0], color='red', label='data')
        plotting.finish_plot(figure, axis, tmp_path, 'theme', 'png', 'best', xlabel='x', ylabel='y')

        assert axis.get_facecolor() == to_rgba(background)
        assert axis.xaxis.label.get_color() == foreground
        assert plotting.foreground_color() == foreground
        assert all(text.get_color() == foreground for text in axis.get_legend().get_texts())
        assert axis.get_legend().get_frame_on()
        assert axis.get_legend().get_frame().get_alpha() == 1.0
        filename = 'theme_darktheme.png' if typeplotback == 'dark' else 'theme.png'
        with Image.open(tmp_path / filename) as image:
            assert image.convert('RGB').getpixel((0, 0)) == tuple(int(channel * 255) for channel in to_rgba(background)[:3])
        if typeplotback == 'dark':
            plotting.configure_plotting('white')
            assert plotting.figure_path(tmp_path, 'theme').name == 'theme.png'
            assert not plotting.figure_already_exists(tmp_path, 'theme')


def test_earth_evolution_uses_its_measured_temperature_range(tmp_path, monkeypatch):
    import runpy
    from types import SimpleNamespace
    import numpy as np

    monkeypatch.syspath_prepend(str(EXAMPLE_PATH.parent))
    namespace = runpy.run_path(str(EXAMPLE_PATH.with_name("plot_earth.py")))
    globals_used = namespace["main"].__globals__
    monkeypatch.setitem(globals_used, "parse_plot_args", lambda _: SimpleNamespace(
        output_dir=tmp_path, typefileplot="png", typeverb=0, typeplotback="white"))
    save = globals_used["finish_plot"]
    captured = []

    def check_limits(figure, axis, directory, stem, *args, **kwargs):
        save(figure, axis, directory, stem, *args, **kwargs)
        if stem == "02_earth_temperature_evolution":
            values = np.concatenate([np.asarray(line.get_ydata()) for line in axis.lines])
            lower, upper = axis.get_ylim()
            assert lower <= values.min() and upper >= values.max()
            assert upper - lower < 2 * np.ptp(values)
            captured.append(stem)

    monkeypatch.setitem(globals_used, "finish_plot", check_limits)
    namespace["main"]()
    assert captured == ["02_earth_temperature_evolution"]