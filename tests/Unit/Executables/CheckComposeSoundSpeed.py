# Distributed under the MIT License.
# See LICENSE.txt for details.

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestComposeSoundSpeed(unittest.TestCase):
    def test_sound_speed(self):
        source = Path(__file__).resolve().parents[1] / "IO"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("eos.parameters", "eos.quantities", "eos.table"):
                shutil.copy(source / name, root)
            output = root / "output.h5"
            command = [
                executable,
                "--compose-directory",
                directory,
                "--check-sound-speed",
            ]

            def check(success, expected, *options):
                result = subprocess.run(
                    [*command, *options],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self.assertEqual(
                    result.returncode, 0 if success else 1, result.stdout
                )
                self.assertIn(expected, result.stdout)

            table = root / "eos.table"
            rows = [line.split() for line in table.read_text().splitlines()]

            def write_table():
                table.write_text("".join(" ".join(row) + "\n" for row in rows))

            check(True, "Checked 24")
            options = ["--output", str(output), "--eos-subfile", "/EosTable"]
            check(False, "Available options", *options[:2])
            check(False, "Available options", *options[2:])
            # Q12 is the eighth quantity after the three coordinates.
            rows[0][10], rows[1][10] = "0", "1"
            write_table()
            check(True, "Checked 24", *options)
            original = output.read_bytes()
            rows[17][10], rows[23][10] = "1.0000000000000002", "-0.1"
            write_table()
            check(False, "1 negative, 1 superluminal", *options)
            self.assertEqual(output.read_bytes(), original)
            output.unlink()
            check(False, "row 18 (iT=1, in_b=1, iYe=2)", *options)
            self.assertFalse(output.exists())
            for value in ("nan", "inf", "invalid"):
                rows[17][10] = value
                write_table()
                check(False, "sound speed squared")
            table.write_text("")
            check(False, "coordinates at row 1")
            quantities = root / "eos.quantities"
            quantities.write_text(
                quantities.read_text().replace("11 12", "11 13")
            )
            rows[17][10] = "0.5"
            write_table()
            check(False, "missing sound speed squared")


if __name__ == "__main__":
    executable = sys.argv.pop(1)
    unittest.main()
