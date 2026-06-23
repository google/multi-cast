# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for Model Context Protocol (MCP) server functions."""

import json
import os
from unittest import mock

from pyfakefs import fake_filesystem_unittest
import yaml

from google3.corp.gtech.ads.solutions.multi_cast import mcp_server
from google3.testing.pybase import googletest


class McpServerTest(fake_filesystem_unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.setUpPyfakefs()
    # Mocking standard Google Cloud SDK modules
    self.mock_jobs_client = self.enterContext(
        mock.patch.object(mcp_server.run_v2, "JobsClient", autospec=True)
    )
    self.mock_executions_client = self.enterContext(
        mock.patch.object(mcp_server.run_v2, "ExecutionsClient", autospec=True)
    )
    self.mock_storage_client = self.enterContext(
        mock.patch.object(mcp_server.storage, "Client", autospec=True)
    )

  def test_configure_forecasting_run_merges_base_and_overrides(self):
    base_config = {
        "tag": "default_tag",
        "default": {"prediction_column": "clicks", "country_name": "US"},
        "cloud": {"project_id": "base-project"},
    }
    # Create fake params_base.yaml
    self.fs.create_file(
        os.path.join(os.getcwd(), "params_base.yaml"),
        contents=yaml.dump(base_config),
    )

    result = mcp_server.configure_forecasting_run(
        tag="custom_run",
        project_id="custom-project",
        prediction_column="spend",
        additional_params={"default": {"country_name": "AU"}},
    )

    # Verify deep merge and overrides
    self.assertEqual(result["tag"], "custom_run")
    self.assertEqual(result["cloud"]["project_id"], "custom-project")
    self.assertEqual(result["default"]["prediction_column"], "spend")
    # Verify deep merge preserved/updated nested keys
    self.assertEqual(result["default"]["country_name"], "AU")

  def test_run_dvc_pipeline_success(self):
    mock_client_inst = self.mock_jobs_client.return_value
    mock_operation = mock.Mock()
    mock_operation.operation.name = "operation-123"
    mock_operation.metadata.name = "execution-456"
    mock_client_inst.run_job.return_value = mock_operation

    params = {
        "cloud": {"project_id": "test-project"},
        "tag": "test-tag",
    }

    result = mcp_server.run_dvc_pipeline(
        params=params, job_name="test-job", region="us-central1"
    )

    self.assertEqual(result["execution_name"], "execution-456")
    self.assertEqual(result["operation_name"], "operation-123")

    # Verify the SDK was called correctly
    mock_client_inst.run_job.assert_called_once()
    call_args = mock_client_inst.run_job.call_args[1]["request"]
    self.assertEqual(
        call_args.name,
        "projects/test-project/locations/us-central1/jobs/test-job",
    )
    # Verify payload was stringified
    payload_sent = call_args.overrides.container_overrides[0].args[0]
    self.assertEqual(json.loads(payload_sent)["tag"], "test-tag")

  def test_run_dvc_pipeline_missing_project_id_raises_value_error(self):
    params = {"cloud": {"project_id": "<INSERT_PROJECT_ID>"}}
    with self.assertRaises(ValueError):
      mcp_server.run_dvc_pipeline(params=params)

  def test_get_forecasting_results_succeeded_fetches_gcs(self):
    # Setup mock execution
    mock_exec_client_inst = self.mock_executions_client.return_value
    mock_execution = mock.Mock()
    mock_execution.succeeded_count = 1
    mock_execution.failed_count = 0
    mock_execution.running_count = 0

    # Mock container arguments on execution template to track params
    original_params = {
        "tag": "test_tag",
        "cloud": {
            "bucket_name": "test_bucket",
            "upload_path": "test_output",
            "incoming_file": "source.csv",
        },
    }
    mock_container = mock.Mock()
    mock_container.args = [json.dumps(original_params)]
    mock_execution.template.containers = [mock_container]
    mock_exec_client_inst.get_execution.return_value = mock_execution

    # Setup mock GCS
    mock_storage_client_inst = self.mock_storage_client.return_value
    mock_bucket = mock_storage_client_inst.bucket.return_value
    mock_blob = mock_bucket.blob.return_value
    mock_blob.exists.return_value = True

    # Simulate different file contents for metrics.json vs data.csv
    # We will simulate standard file reads directly because mocking
    # download_as_text is simpler.
    mock_blob.download_as_text.side_effect = [
        '{"mape": 0.05}',  # Prophet metrics
        '{"mape": 0.08}',  # TimesFM metrics
        '{"mape": 0.07}',  # Arima+ metrics
        "date,spend\n2026-01-01,100\n2026-01-02,150",  # CSV preview
    ]

    result = mcp_server.get_forecasting_results(
        execution_name="test_execution", preview_rows=5
    )

    self.assertEqual(result["status"], "SUCCEEDED")
    self.assertEqual(result["tag"], "test_tag")
    # Verify GCS access
    mock_storage_client_inst.bucket.assert_called_with("test_bucket")

    # Verify metrics read attempt
    self.assertIn("prophet", result["metrics"])
    self.assertEqual(result["metrics"]["prophet"]["mape"], 0.05)

    # Verify preview parsing
    self.assertEqual(len(result["consolidated_preview"]), 2)
    self.assertEqual(result["consolidated_preview"][0]["spend"], "100")

  def test_get_forecasting_results_running_avoids_gcs(self):
    mock_exec_client_inst = self.mock_executions_client.return_value
    mock_execution = mock.Mock()
    mock_execution.succeeded_count = 0
    mock_execution.failed_count = 0
    mock_execution.running_count = 1
    mock_execution.template = None  # No params recoverable but that's fine
    mock_exec_client_inst.get_execution.return_value = mock_execution

    result = mcp_server.get_forecasting_results("test_execution")

    self.assertEqual(result["status"], "RUNNING")
    # Ensure GCS was not touched
    self.mock_storage_client.return_value.bucket.assert_not_called()


if __name__ == "__main__":
  googletest.main()
