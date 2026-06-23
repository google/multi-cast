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

"""Model Context Protocol (MCP) Server wrapper for Multi-Cast forecasting suite.

Enables LLM agents to autonomously configure, orchestrate DVC pipelines, and
retrieve consolidated predictive benchmarking insights via standard MCP tools.
"""

import json
import os
from typing import Any, Dict, Optional

from absl import app
from absl import logging
from google.cloud import run_v2
from google.cloud import storage
from mcp.server.fastmcp import server as fastmcp_server
import uvicorn
import yaml

from common import utils

# Initialize FastMCP Server instance
mcp = fastmcp_server.FastMCP("Multi-Cast Forecasting MCP Server")

# Explicitly disable DNS rebinding protection to enable execution behind
# Cloud Run GFE reverse proxies which use dynamically generated target
# subdomains.
if hasattr(mcp, "settings") and hasattr(mcp.settings, "transport_security"):
  ts_settings = mcp.settings.transport_security
  if ts_settings:
    ts_settings.enable_dns_rebinding_protection = False


@mcp.tool()
def configure_forecasting_run(
    tag: str = "demo_run",
    data_filter: str = "",
    start_date: str = "2026-01-01",
    end_date: str = "2026-01-30",
    bucket_name: str = "my-gcs-bucket",
    dataset_id: str = "my_dataset",
    project_id: str = "my-gcp-project",
    upload_path: str = "outputs",
    incoming_file: str = "data/raw/source.csv",
    prediction_window: int = 30,
    date_column: str = "date_id",
    prediction_column: str = "spend",
    trial_num: int = 20,
    additional_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
  """Configures hyperparameter boundaries, cloud storage contexts, and operational overrides for the forecasting run.

  Args:
      tag: Unique namespace identifier for the execution context.
      data_filter: Query string to filter input data (e.g. 'brand == "BrandA"').
        Leave empty for full dataset.
      start_date: Start date boundary for generating future long-term forecasts.
      end_date: End date boundary for generating future long-term forecasts.
      bucket_name: Target Google Cloud Storage bucket identifier.
      dataset_id: Target BigQuery dataset identifier.
      project_id: Target GCP project identifier.
      upload_path: GCS prefix path for archiving pipeline artifacts.
      incoming_file: Local path pointing to the raw input CSV dataset.
      prediction_window: Number of future days to forecast across modeling
        engines.
      date_column: Header label representing the timestamp series in input
        dataframe.
      prediction_column: Header label representing the target prediction series
        in input dataframe.
      trial_num: Number of Optuna hyperparameter tuning iterations.
      additional_params: Optional arbitrary nested parameter overrides (e.g.
        prophet_hyper, fit_model) to be merged into configuration.

  Returns:
      Dictionary representing the complete, merged operational pipeline
      configuration.
  """
  sandbox_dir = os.getcwd()
  base_config_path = os.path.join(sandbox_dir, "params_base.yaml")

  # Load baseline configuration as template
  params: Dict[str, Any] = {}
  if os.path.exists(base_config_path):
    try:
      with open(base_config_path, "r") as f:
        params = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
      logging.error("Failed to parse base config: %s", e)

  # Base structured overrides mapping precisely to params_base.yaml structure
  overrides: Dict[str, Any] = {
      "tag": tag,
      "data_filter": data_filter,
      "generate_forecast": {
          "start_date": start_date,
          "end_date": end_date,
      },
      "cloud": {
          "bucket_name": bucket_name,
          "dataset_id": dataset_id,
          "project_id": project_id,
          "upload_path": upload_path,
          "incoming_file": incoming_file,
      },
      "default": {
          "date_column": date_column,
          "prediction_column": prediction_column,
      },
      "fit_model": {
          "trial_num": trial_num,
          "horizon": f"{prediction_window} days",
      },
      "forecast_arima_plus": {"prediction_window": prediction_window},
      "forecast_timesfm": {"prediction_window": prediction_window},
  }

  # Deep merge standard overrides into baseline
  utils.dict_merge(params, overrides)

  # Deep merge any arbitrary additional nested parameters provided by the caller
  if additional_params:
    utils.dict_merge(params, additional_params)

  logging.info("Generated complete configuration payload for tag: %s", tag)
  return params


@mcp.tool()
def run_dvc_pipeline(
    params: Dict[str, Any],
    job_name: str = "multi-cast-batch-job",
    region: str = "us-central1",
) -> Dict[str, str]:
  """Executes the complete forecasting pipeline DAG by triggering a Cloud Run Job.

  Args:
      params: Complete merged configuration dictionary (from
        configure_forecasting_run).
      job_name: The name of the target Cloud Run Job.
      region: The GCP region where the Job resides.

  Returns:
      Dictionary containing the execution name for tracking.
  """
  project_id = params.get("cloud", {}).get("project_id")
  if not project_id or project_id == "<INSERT_PROJECT_ID>":
    raise ValueError("Valid Project ID missing in parameters.")

  job_path = f"projects/{project_id}/locations/{region}/jobs/{job_name}"

  # Serialize params to JSON string
  payload_json = json.dumps(params)

  logging.info("Triggering Cloud Run Job: %s with overrides", job_path)

  client = run_v2.JobsClient()
  request = run_v2.RunJobRequest(
      name=job_path,
      overrides={"container_overrides": [{"args": [payload_json]}]},
  )

  try:
    operation = client.run_job(request=request)
    # Extract execution name directly from operation metadata
    execution_name = operation.metadata.name
    logging.info("Job triggered successfully. Execution: %s", execution_name)
    return {
        "execution_name": execution_name,
        "operation_name": operation.operation.name,
    }
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception("Failed to trigger Cloud Run Job")
    return {"error": f"Failed to trigger Cloud Run Job: {e}"}


@mcp.tool()
def get_forecasting_results(
    execution_name: str, preview_rows: int = 30
) -> Dict[str, Any]:
  """Retrieves pipeline execution status and consolidated forecasting artifacts from GCS.

  Args:
      execution_name: Full resource name of the Cloud Run Job execution.
      preview_rows: Number of consolidated forecasting data rows to return in
        preview.

  Returns:
      Dictionary comprising execution status, metrics, and GCS artifact
      locations.
  """
  client = run_v2.ExecutionsClient()
  try:
    execution = client.get_execution(name=execution_name)
  except Exception as e:  # pylint: disable=broad-exception-caught
    return {"error": f"Failed to retrieve execution: {e}"}

  # Determine status based on task counts
  status = "UNKNOWN"
  if execution.succeeded_count > 0:
    status = "SUCCEEDED"
  elif execution.failed_count > 0:
    status = "FAILED"
  elif execution.running_count > 0:
    status = "RUNNING"
  elif hasattr(execution, "reconciling") and execution.reconciling:
    status = "RECONCILING"
  else:
    status = "PENDING"

  summary = {"status": status, "execution_name": execution_name}

  # Recover params from container arguments
  params = {}
  try:
    if execution.template and execution.template.containers:
      args = execution.template.containers[0].args
      if args:
        params = json.loads(args[0])
  except (AttributeError, IndexError, json.JSONDecodeError) as e:
    logging.warning("Failed to recover params from execution metadata: %s", e)
    summary["warning"] = (
        "Could not recover original parameters from execution metadata."
    )
    return summary

  # Extract key config
  cloud_config = params.get("cloud", {})
  bucket_name = cloud_config.get("bucket_name")
  upload_path = cloud_config.get("upload_path", "outputs")
  incoming_file = cloud_config.get("incoming_file")
  tag = params.get("tag")

  summary["tag"] = tag

  # Build artifacts list as requested
  summary["artifacts"] = [
      (
          "Final Result |"
          f" gs://{bucket_name}/{upload_path}/data/collect_forecasts/{tag}.csv"
      ),
      (
          "Cleaned Data |"
          f" gs://{bucket_name}/{upload_path}/data/clean_data/{tag}.csv"
      ),
      (
          "Evaluate PNG Arima+ |"
          f" gs://{bucket_name}/{upload_path}/data/evaluate/arima_plus/{tag}_plot.png"
      ),
      (
          "Evaluate PNG Prophet |"
          f" gs://{bucket_name}/{upload_path}/data/evaluate/prophet/{tag}_plot.png"
      ),
      (
          "Evaluate PNG TimesFM |"
          f" gs://{bucket_name}/{upload_path}/data/evaluate/timesfm/{tag}_plot.png"
      ),
      (
          "Evaluate Metrics Arima+ |"
          f" gs://{bucket_name}/{upload_path}/data/evaluate/arima_plus/{tag}_metrics.json"
      ),
      (
          "Evaluate Metrics Prophet |"
          f" gs://{bucket_name}/{upload_path}/data/evaluate/prophet/{tag}_metrics.json"
      ),
      (
          "Evaluate Metrics TimesFM |"
          f" gs://{bucket_name}/{upload_path}/data/evaluate/timesfm/{tag}_metrics.json"
      ),
      (
          "Source Plot |"
          f" gs://{bucket_name}/{upload_path}/plots/plot_time_series/{tag}.png"
      ),
      f"Source | gs://{bucket_name}/{incoming_file}",
  ]

  # If succeeded, fetch metrics and preview from GCS
  if status == "SUCCEEDED":
    summary["metrics"] = {}
    summary["consolidated_preview"] = []

    try:
      storage_client = storage.Client()
      bucket = storage_client.bucket(bucket_name)

      # Read metrics
      for engine in ["prophet", "timesfm", "arima_plus"]:
        metrics_path = (
            f"{upload_path}/data/evaluate/{engine}/{tag}_metrics.json"
        )
        blob = bucket.blob(metrics_path)
        if blob.exists():
          try:
            content = blob.download_as_text()
            summary["metrics"][engine] = json.loads(content)
          except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning("Failed to read metrics for %s: %s", engine, e)

      # Read CSV preview
      collect_path = f"{upload_path}/data/collect_forecasts/{tag}.csv"
      blob = bucket.blob(collect_path)
      if blob.exists():
        try:
          content = blob.download_as_text()
          lines = [
              line.strip().split(",")
              for line in content.splitlines()[: preview_rows + 1]
          ]
          if lines:
            headers = lines[0]
            summary["consolidated_preview"] = [
                dict(zip(headers, row)) for row in lines[1:]
            ]
        except Exception as e:  # pylint: disable=broad-exception-caught
          logging.warning("Failed to read consolidated preview: %s", e)

    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Failed to access GCS artifacts: %s", e)
      summary["warning"] = f"Failed to access GCS artifacts: {e}"

  return summary


def main(argv: list[str]) -> None:
  """Initializes and starts the FastMCP server adapting transport layer dynamically."""
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")

  # Autonomously detect execution environment: switch to explicit uvicorn ASGI
  # binding on 0.0.0.0 in Cloud Run
  if os.environ.get("K_SERVICE"):
    port = int(os.environ.get("PORT", 8080))
    logging.info(
        "Cloud Run environment detected. Starting ASGI app via uvicorn on"
        " 0.0.0.0:%d...",
        port,
    )
    asgi_app = None

    # Extended probe list covering known public and factory ASGI accessors
    for attr in [
        "sse_app",
        "streamable_http_app",
        "get_asgi_app",
        "get_starlette_app",
        "to_asgi_app",
        "asgi",
        "app",
        "get_app",
        "starlette_app",
        "fastapi_app",
    ]:
      if hasattr(mcp, attr):
        val = getattr(mcp, attr)
        asgi_app = val() if callable(val) else val
        break

    # Secondary probe list covering known private attributes
    if not asgi_app:
      for p_attr in [
          "_asgi_app",
          "_starlette_app",
          "_app",
          "_server",
          "_starlette",
          "_asgi",
          "_mcp_server",
          "server",
      ]:
        if hasattr(mcp, p_attr):
          pval = getattr(mcp, p_attr)
          asgi_app = pval() if callable(pval) else pval
          break

    if not asgi_app:
      available_attrs = [a for a in dir(mcp) if not a.startswith("__")]
      raise RuntimeError(
          "Fatal: Could not extract underlying ASGI app from FastMCP instance."
          f" Available attributes on mcp object: {available_attrs}"
      )

    # Clean production-grade ASGI boot using uvicorn binding on 0.0.0.0
    uvicorn.run(asgi_app, host="0.0.0.0", port=port)
  else:
    logging.info(
        "Local environment detected. Starting FastMCP via stdio transport..."
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
  app.run(main)
