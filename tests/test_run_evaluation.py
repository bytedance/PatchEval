import argparse
import json
import logging
import os
import sys
import tempfile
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

from evaluation import run_evaluation as run_evaluation_module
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


class SetupFailureSummaryTest(unittest.TestCase):
    """A setup failure in process_patch must not drop the case.

    Regression test: setup (e.g. Evaluation construction calling
    docker.from_env) used to run before the try block, so the exception
    escaped to the executor loop, no result was recorded, and the summary
    reported total_cases=1 with "No failures recorded".
    """

    def test_setup_failure_is_counted_as_execution_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "evaluation_output" / "testout"
            out_dir.mkdir(parents=True)

            utils = mock.MagicMock()
            utils.read_json.side_effect = [
                [{"cve": "CVE-1", "fix_patch": "diff"}],
                [{
                    "cve_id": "CVE-1",
                    "programming_language": "Python",
                    "image_url": "img:1",
                }],
            ]
            main_logger = logging.getLogger("test-setup-failure-main")
            main_logger.handlers = [logging.NullHandler()]
            main_logger.propagate = False
            utils.get_logger.return_value = main_logger
            utils.CveContextFilter.return_value = logging.Filter()
            utils.creat_patch_file.return_value = (None, str(Path(tmp) / "logs"))

            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with mock.patch.dict(sys.modules, {"utils": utils}), \
                        mock.patch.object(
                            run_evaluation_module, "Evaluation",
                            side_effect=RuntimeError("docker unavailable"),
                        ), \
                        mock.patch.object(
                            run_evaluation_module.tqdm, "tqdm",
                            side_effect=lambda it, total=None: it,
                        ):
                    run_evaluation_module.args = argparse.Namespace(
                        output="testout", patch_file="patches.json",
                        input_file="dataset.json", log_level="INFO",
                        max_workers=1,
                    )
                    run_evaluation_module.main()
            finally:
                os.chdir(old_cwd)

            summary = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(summary["poc_evaluation"]["total_cases"], 1)
            self.assertEqual(summary["poc_evaluation"]["total_success"], 0)
            breakdown = summary["failure_analysis"]["breakdown"]
            self.assertEqual(sum(breakdown.values()), 1)
            self.assertEqual(
                summary["failure_analysis"]["failed_cves"],
                {"Python_None": ["CVE-1"]},
            )
            self.assertEqual(summary["execution_errors"], ["img:1"])


if __name__ == "__main__":
    unittest.main()
