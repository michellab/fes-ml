"""The checks of the window and switching output files (fes_ml.io.output) when they are opened again."""

import h5py
import numpy as np
import pytest

from fes_ml.io import output

LABELS = ["a", "b"]


def _window(path, samples=3):
    with output.WindowWriter(path, 0, 300.0, LABELS) as writer:
        for i in range(samples):
            writer.add_sample([float(i), float(i) + 1.0])


def test_a_window_file_continues_from_the_checkpoint(tmp_path):
    path = str(tmp_path / "run_window_0.h5")
    _window(path)
    with output.WindowWriter(path, 0, 300.0, LABELS, keep_samples=2) as writer:
        writer.add_sample([9.0, 9.0])
    np.testing.assert_array_equal(output.read_window(path).u_kn, [[0.0, 1.0, 9.0], [1.0, 2.0, 9.0]])


def test_a_window_file_of_another_window_or_with_too_few_samples_is_refused(tmp_path):
    path = str(tmp_path / "run_window_0.h5")
    _window(path)
    with pytest.raises(ValueError, match="holds window 0 with 2 states, not window 1 with 2 states."):
        output.WindowWriter(path, 1, 300.0, LABELS, keep_samples=2)
    with pytest.raises(ValueError, match="holds window 0 with 2 states, not window 0 with 3 states."):
        output.WindowWriter(path, 0, 300.0, LABELS + ["c"], keep_samples=2)
    with pytest.raises(ValueError, match="has 3 samples, but the checkpoint has 5."):
        output.WindowWriter(path, 0, 300.0, LABELS, keep_samples=5)
    # The file is closed and unchanged after each refusal
    assert output.read_window(path).u_kn.shape == (2, 3)


def test_a_switching_file_of_a_newer_format_is_refused(tmp_path):
    path = output.switching_file(str(tmp_path / "run"))
    with output.SwitchingWriter(path, 300.0, LABELS, nsteps=10) as writer:
        writer.add_work("forward", 1.5)
    assert output.read_switching(path).forward_work.tolist() == [1.5]
    with h5py.File(path, "a") as handle:
        handle.attrs["format"] = output.FORMAT + 1
    with pytest.raises(ValueError, match="update fes-ml"):
        output.read_switching(path)
