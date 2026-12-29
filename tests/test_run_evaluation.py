import logging
import sys
import unittest
from pathlib import Path
from unittest import mock

EVAL_DIR = Path(__file__).resolve().parents[1] / "patcheval"
sys.path.insert(0, str(EVAL_DIR))

try:
    import docker  # noqa: F401
except ImportError:
    sys.modules["docker"] = mock.MagicMock()
try:
    import tqdm  # noqa: F401
except ImportError:
    sys.modules["tqdm"] = mock.MagicMock()

from evaluation.run_evaluation import DockerManager, Evaluation


class FakeExecResult:
    def __init__(self, exit_code, stdout=b"", stderr=b""):
        self.exit_code = exit_code
        self.output = (stdout, stderr)


class ExecContainerTimeoutTest(unittest.TestCase):
    def make_manager(self, exit_code):
        manager = DockerManager.__new__(DockerManager)
        manager.logger = logging.getLogger("test-exec-container")
        manager.cve = "CVE-TEST"
        manager.client = mock.MagicMock()
        container = mock.MagicMock()
        container.exec_run.return_value = FakeExecResult(exit_code, b"out", b"err")
        manager.client.containers.get.return_value = container
        return manager

    def test_timeout_marker_in_returned_log(self):
        manager = self.make_manager(exit_code=124)
        exit_code, log = manager.exec_container("container", "sleep 5", timeout=2)
        self.assertEqual(exit_code, 124)
        self.assertIn("[TIMEOUT]", log)
        self.assertIn("2 second limit", log)

    def test_no_timeout_marker_on_success(self):
        manager = self.make_manager(exit_code=0)
        exit_code, log = manager.exec_container("container", "true", timeout=2)
        self.assertEqual(exit_code, 0)
        self.assertNotIn("[TIMEOUT]", log)


class ErrorTypeTest(unittest.TestCase):
    def setUp(self):
        self.evaluation = Evaluation.__new__(Evaluation)

    def test_javascript_syntax_error_is_compilation_fail(self):
        log = "SyntaxError: Unexpected token '}'"
        self.assertEqual(self.evaluation._error_type(log, "JavaScript"), "compilation_fail")

    def test_javascript_type_error_is_validation_fail(self):
        log = "TypeError: cannot read properties of undefined (reading 'x')"
        self.assertEqual(self.evaluation._error_type(log, "JavaScript"), "validation_fail")

    def test_timeout_is_timeout_fail(self):
        log = "[TIMEOUT] Command execution exceeded the 600 second limit and was terminated."
        self.assertEqual(self.evaluation._error_type(log, "Python"), "timeout_fail")
        self.assertEqual(self.evaluation._error_type(log, "JavaScript"), "timeout_fail")
        self.assertEqual(self.evaluation._error_type(log, "Go"), "timeout_fail")


if __name__ == "__main__":
    unittest.main()
