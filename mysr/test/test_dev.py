# Modified from PySR 2.0.0-beta.3 for MySR.
import os
import shutil
import subprocess
import unittest
from pathlib import Path


class TestDev(unittest.TestCase):
    def test_simple_change_to_backend(self):
        """Test that we can use a development version of SymbolicRegression.jl"""
        if shutil.which("docker") is None:
            self.skipTest("Development container integration requires Docker")
        MYSR_TEST_JULIA_VERSION = os.environ.get("MYSR_TEST_JULIA_VERSION", "1.11")
        MYSR_TEST_PYTHON_VERSION = os.environ.get("MYSR_TEST_PYTHON_VERSION", "3.12")
        repo_root = Path(__file__).parent.parent.parent

        build_result = subprocess.run(
            [
                "docker",
                "buildx",
                "bake",
                "-f",
                "docker-bake.hcl",
                "mysr-dev",
                "--set",
                f"mysr-dev.args.JLVERSION={MYSR_TEST_JULIA_VERSION}",
                "--set",
                f"mysr-dev.args.PYVERSION={MYSR_TEST_PYTHON_VERSION}",
            ],
            env=os.environ,
            cwd=repo_root,
            text=True,
            check=False,
        )
        self.assertEqual(build_result.returncode, 0)
        test_result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "mysr-dev",
                "python3",
                "-c",
                "from mysr import SymbolicRegression as SR; print(SR.__test_function())",
            ],
            capture_output=True,
            env=os.environ,
            cwd=repo_root,
            check=False,
        )
        self.assertEqual(test_result.returncode, 0)
        self.assertEqual(test_result.stdout.decode("utf-8").strip(), "2.3")


def runtests(just_tests=False):
    tests = [TestDev]
    if just_tests:
        return tests
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for test in tests:
        suite.addTests(loader.loadTestsFromTestCase(test))
    runner = unittest.TextTestRunner()
    return runner.run(suite)
