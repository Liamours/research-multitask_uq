"""Tests for the shared panel geometry and the run logger.

The geometry tests pin the arithmetic against the three layouts that were solved separately before
this module existed, so a change that would move a panel fails here rather than in a rendered figure.
"""
from __future__ import annotations

import json
import logging
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from wbbs_lguq import runlog
from wbbs_lguq.viz.image_grid import GridSpec

TEXT_WIDTH_IN = 6.53


class SpecArithmeticTests(unittest.TestCase):
    def test_panel_width_falls_out_of_the_margins(self):
        spec = GridSpec(figure_width_in=10.0, rows=1, columns=4, panel_aspect=1.0,
                        left_in=0.5, right_in=0.5, gap_in=0.2)
        self.assertAlmostEqual((10.0 - 1.0 - 3 * 0.2) / 4, spec.panel_width_in)

    def test_a_gutter_takes_width_from_the_panels_not_from_the_margin(self):
        without = GridSpec(figure_width_in=10.0, rows=1, columns=2, panel_aspect=1.0)
        with_gutter = GridSpec(figure_width_in=10.0, rows=1, columns=2, panel_aspect=1.0,
                               gutter_in=2.0)
        self.assertAlmostEqual(5.0, without.panel_width_in)
        self.assertAlmostEqual(4.0, with_gutter.panel_width_in)

    def test_a_ratio_gap_solves_to_the_same_width_as_the_hand_written_form(self):
        # The qualitative figure wrote this as TEXT_WIDTH * (right - left) / (n + (n - 1) * gap).
        columns, gap, margin = 6, 0.03, 0.004 * TEXT_WIDTH_IN
        spec = GridSpec(figure_width_in=TEXT_WIDTH_IN, rows=3, columns=columns, panel_aspect=2.0,
                        left_in=margin, right_in=margin, gap_ratio=gap)
        expected = TEXT_WIDTH_IN * (0.996 - 0.004) / (columns + (columns - 1) * gap)
        self.assertAlmostEqual(expected, spec.panel_width_in, places=9)

    def test_a_ratio_gap_scales_with_the_panel(self):
        spec = GridSpec(figure_width_in=10.0, rows=1, columns=3, panel_aspect=1.0, gap_ratio=0.10)
        self.assertAlmostEqual(0.10 * spec.panel_width_in, spec.column_gap_in)

    def test_pinning_the_panel_lets_the_right_margin_absorb_the_remainder(self):
        # The filtering figure pins a 1.58 in square panel beside a 1.32 in label gutter.
        spec = GridSpec(figure_width_in=TEXT_WIDTH_IN, rows=4, columns=3, panel_aspect=1.0,
                        fixed_panel_width_in=1.58, gutter_in=1.32, gap_in=0.05,
                        header_in=0.20, footer_in=0.28)
        self.assertAlmostEqual(1.58, spec.panel_width_in)
        self.assertAlmostEqual(4 * 1.58 + 3 * 0.05 + 0.20 + 0.28, spec.figure_height_in)

    def test_height_counts_caption_bands_and_row_gaps_once_each(self):
        # The bone-label figure: two rows, a caption band above each, one gap between, key below.
        spec = GridSpec(figure_width_in=TEXT_WIDTH_IN, rows=2, columns=5, panel_aspect=2.5,
                        left_in=0.02, right_in=0.02, footer_in=0.46, row_caption_in=0.17,
                        gap_in=0.05, row_gap_in=0.10)
        expected = 2 * (spec.panel_height_in + 0.17) + 0.10 + 0.46
        self.assertAlmostEqual(expected, spec.figure_height_in)

    def test_aspect_drives_the_panel_height(self):
        spec = GridSpec(figure_width_in=8.0, rows=1, columns=2, panel_aspect=2.0)
        self.assertAlmostEqual(2.0 * spec.panel_width_in, spec.panel_height_in)

    def test_overfull_width_names_what_is_left(self):
        spec = GridSpec(figure_width_in=1.0, rows=1, columns=4, panel_aspect=1.0, gutter_in=2.0)
        with self.assertRaisesRegex(ValueError, "No width left"):
            _ = spec.panel_width_in

    def test_giving_a_gap_twice_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            GridSpec(figure_width_in=8.0, rows=1, columns=2, panel_aspect=1.0,
                     gap_in=0.1, gap_ratio=0.1)


class GridPlacementTests(unittest.TestCase):
    """Placement needs matplotlib, which one of the two environments does not carry."""

    def setUp(self):
        try:
            import matplotlib
        except ModuleNotFoundError as missing:
            self.skipTest(f"needs {missing.name}, absent in this environment")
        matplotlib.use("Agg")

    PANEL_ASPECT = 0.8      # 3 rows of a taller panel would exceed the 9 in page limit

    def _grid(self, **overrides):
        from wbbs_lguq.viz.image_grid import build_grid
        spec = GridSpec(figure_width_in=8.0, rows=3, columns=4, panel_aspect=self.PANEL_ASPECT,
                        header_in=0.3, footer_in=0.3, gap_in=0.05, **overrides)
        return build_grid(spec)

    def test_every_panel_is_created_and_none_overlap_vertically(self):
        grid = self._grid()
        self.assertEqual((3, 4), grid.axes.shape)
        tops = [axis.get_position().y1 for axis in grid.axes[:, 0]]
        bottoms = [axis.get_position().y0 for axis in grid.axes[:, 0]]
        for upper in range(2):
            self.assertGreater(bottoms[upper], tops[upper + 1],
                               "a row overlaps the row below it")

    def test_panels_hold_the_requested_aspect_in_inches(self):
        grid = self._grid()
        position = grid.axes[0, 0].get_position()
        width_in = position.width * grid.spec.figure_width_in
        height_in = position.height * grid.spec.figure_height_in
        self.assertAlmostEqual(self.PANEL_ASPECT, height_in / width_in, places=6)

    def test_the_header_is_left_free_above_the_first_row(self):
        grid = self._grid()
        top = grid.axes[0, 0].get_position().y1
        self.assertAlmostEqual(1.0 - 0.3 / grid.spec.figure_height_in, top, places=6)

    def test_the_footer_is_left_free_below_the_last_row(self):
        grid = self._grid()
        bottom = grid.axes[-1, 0].get_position().y0
        self.assertAlmostEqual(0.3 / grid.spec.figure_height_in, bottom, places=6)

    def test_positions_survive_a_draw(self):
        """The gotcha this module exists for: a layout engine silently moving the axes.

        Asserted against a real draw rather than against `get_layout_engine()`, which returns a
        placeholder object rather than None even after `set_layout_engine("none")`. What matters is
        that the fractions asked for are the fractions rendered.
        """
        grid = self._grid()
        before = [axis.get_position().bounds for axis in grid.axes.ravel()]
        grid.figure.canvas.draw()
        after = [axis.get_position().bounds for axis in grid.axes.ravel()]
        for requested, rendered in zip(before, after):
            for one, other in zip(requested, rendered):
                self.assertAlmostEqual(one, other, places=9,
                                       msg="a layout engine moved the axes during draw")

    def test_a_grid_taller_than_the_page_limit_is_refused(self):
        from wbbs_lguq.viz.image_grid import build_grid
        with self.assertRaisesRegex(ValueError, "over the"):
            build_grid(GridSpec(figure_width_in=8.0, rows=12, columns=1, panel_aspect=4.0))


class RunLogTests(unittest.TestCase):
    def setUp(self):
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        patch = mock.patch.object(runlog, "LOGS", Path(self._temporary.name))
        patch.start()
        self.addCleanup(patch.stop)
        runlog._log_files.clear()

    def _fresh(self, name: str, **kwargs) -> logging.Logger:
        logger = runlog.configure(name, **kwargs)
        self.addCleanup(lambda: [logger.removeHandler(h) or h.close() for h in logger.handlers[:]])
        return logger

    def test_writes_one_file_per_script_under_its_own_directory(self):
        log = self._fresh("some_script.py")
        log.info("a line")
        written = list(Path(self._temporary.name).glob("some_script/*.log"))
        self.assertEqual(1, len(written))
        self.assertIn("a line", written[0].read_text(encoding="utf-8"))

    def test_the_file_header_records_how_the_run_was_invoked(self):
        self._fresh("header_script.py")
        text = runlog.current_log_file("header_script.py").read_text(encoding="utf-8")
        for field in ("script", "arguments", "workspace", "python", "started"):
            self.assertIn(field, text)

    def test_configuring_twice_does_not_duplicate_handlers(self):
        first = self._fresh("repeat_script.py")
        count = len(first.handlers)
        self.assertIs(first, runlog.configure("repeat_script.py"))
        self.assertEqual(count, len(first.handlers))

    def test_console_level_filters_but_the_file_keeps_everything(self):
        log = self._fresh("level_script.py", level="WARNING")
        log.debug("quiet detail")
        console = next(h for h in log.handlers if isinstance(h, logging.StreamHandler)
                       and not isinstance(h, logging.FileHandler))
        self.assertEqual(logging.WARNING, console.level)
        self.assertIn("quiet detail",
                      runlog.current_log_file("level_script.py").read_text(encoding="utf-8"))

    def test_file_logging_can_be_turned_off(self):
        log = self._fresh("no_file_script.py", to_file=False)
        log.info("console only")
        self.assertIsNone(runlog.current_log_file("no_file_script.py"))
        self.assertEqual([], list(Path(self._temporary.name).glob("no_file_script/*.log")))

    def test_console_output_carries_the_bare_message(self):
        # Converted print calls must look exactly as they did, so the format has no prefix.
        log = self._fresh("format_script.py")
        console = next(h for h in log.handlers if not isinstance(h, logging.FileHandler))
        self.assertEqual("%(message)s", console.formatter._fmt)

    def test_argparse_flags_are_offered(self):
        import argparse
        parser = runlog.add_logging_arguments(argparse.ArgumentParser())
        parsed = parser.parse_args(["--log-level", "ERROR", "--no-log-file"])
        self.assertEqual("ERROR", parsed.log_level)
        self.assertTrue(parsed.no_log_file)


class ManifestWidthTests(unittest.TestCase):
    """The manifest records the text width its figures were built at, so a document-class change
    surfaces as a validation failure rather than as mixed widths in the compiled PDF."""

    def setUp(self):
        try:
            import matplotlib  # noqa: F401  (figure_output imports figure_style, which needs it)
        except ModuleNotFoundError as missing:
            self.skipTest(f"needs {missing.name}, absent in this environment")
        from wbbs_lguq.viz import figure_output
        self.figure_output = figure_output

    def _with_manifest(self, payload: dict):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "figure-manifest.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        patch = mock.patch.object(self.figure_output, "FIGURE_MANIFEST", path)
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_changed_text_width_is_reported(self):
        self._with_manifest({"text_width_in": 7.16, "figures": []})
        problems = self.figure_output.validate_manifest()
        self.assertTrue(any("7.16" in problem and "rebuild" in problem for problem in problems))

    def test_a_matching_text_width_passes(self):
        from wbbs_lguq.viz.figure_style import TEXT_WIDTH_IN
        self._with_manifest({"text_width_in": TEXT_WIDTH_IN, "figures": []})
        self.assertEqual([], [p for p in self.figure_output.validate_manifest() if "width" in p])

    def test_a_manifest_without_the_field_still_validates(self):
        self._with_manifest({"figures": []})
        self.assertEqual([], [p for p in self.figure_output.validate_manifest() if "width" in p])


if __name__ == "__main__":
    unittest.main()
