from __future__ import annotations

import subprocess
import sys
import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ImportStabilityTests(unittest.TestCase):
    def test_streamlit_file_watcher_is_disabled_to_avoid_module_eviction_races(self):
        config_path = ROOT / ".streamlit" / "config.toml"
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))

        self.assertEqual("none", config["server"]["fileWatcherType"])

    def test_cloud_traceback_import_sequence_succeeds_in_clean_process(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import audit_store; import agents; import tools.data_tools",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )

        self.assertEqual(
            0,
            result.returncode,
            msg=f"Import smoke test failed.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
