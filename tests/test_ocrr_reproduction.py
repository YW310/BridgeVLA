"""Small contract tests. No external datasets, USD installation, or network."""
import base64
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import ocrr_cranfield_probe as probe
    import ocrr_plate_dropout as dropout
    import reproduce_ocrr_report as report
finally:
    sys.path.pop(0)


class ReproductionTests(unittest.TestCase):
    def test_unbalanced_frames_keep_equal_weight(self):
        rows = [{"scan": "a", "x": "1"}]*9 + [{"scan": "b", "x": "5"}]
        self.assertEqual(np.median(report.frame_medians(rows, "x")), 3)

    def test_csv_identity_and_return_status(self):
        header = "scan,trial,returned,shift_mm\n"
        records = ["a,0,1,0.2\n", "a,1,0,\n"]
        data = base64.b64encode((header + "".join(records)).encode()).decode()
        html = f'<a download="ocrr-plate-dropout.csv" href="data:text/csv;base64,{data}">'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dropout.csv"
            def check(lines):
                path.write_text(header + "".join(lines), encoding="utf-8")
                return report.compare_rows(path, html, ["scan", "trial"], 2)[1]
            self.assertTrue(check(records[::-1])["exact"])
            self.assertFalse(check(["a,0,1,0.2000001\n", records[1]])["exact"])
            for invalid in ([records[0]]*2, [records[0]], [records[0], "a,1,1,\n"],
                            [records[0], "a,1,0,0\n"], ["a,0,1,0.21\n", records[1]]):
                with self.assertRaises(ValueError):
                    check(invalid)

    def test_dropout_masks_rotate_with_interface(self):
        local = np.array([[15., 0., 3.], [-15., 0., 3.], [0., 0., 46.], [50., 0., 0.]])
        basis = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        ref = np.eye(3), np.zeros(3)
        center = np.array([24., 60., -400.])
        target = center, np.array([0., 1., 0.])
        scan = local @ basis.T + center
        cases = {(level, side): s for level, side, s in dropout.subsets(scan, ref, target, basis)}
        self.assertEqual(len(cases), 7)
        np.testing.assert_array_equal(cases["original", 0], scan)
        np.testing.assert_array_equal(cases["edge", 1], scan[[1, 2, 3]])
        np.testing.assert_array_equal(cases["edge", -1], scan[[0, 2, 3]])
        np.testing.assert_array_equal(cases["across", -1], scan[2:])

    def test_centroid_is_not_a_hole(self):
        pose = np.eye(3), np.array([42., 2., -300.])
        model_center = np.array([0., 20., -106.082791])
        point, axis = probe.opening(pose, model_center)
        np.testing.assert_allclose(point, pose[1])
        # Axial movement and sign reversal preserve an unoriented centerline.
        self.assertEqual(probe.opening_error((point+axis*9, -axis), (point, axis), axis), (0., 0.))
        self.assertEqual(probe.opening_error(None, (point, axis), axis), ("", ""))


if __name__ == "__main__":
    unittest.main()
