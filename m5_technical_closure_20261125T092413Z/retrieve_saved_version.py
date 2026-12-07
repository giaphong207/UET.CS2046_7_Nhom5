"""Read-only anonymous retrieval of the supplied revised version and outputs.

No execution or upload endpoint is called. All response files are preserved
in a new exclusive attempt directory. A latest page is never treated as an
execution-specific association; a RUN_ID is never a provider session ID.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    context = json.loads((ROOT / "USER_SUPPLIED_REVISED_CONTEXT.json").read_text())
    destination = ROOT / ("saved_version_retrieval_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8])
    destination.mkdir(exist_ok=False)
    requests = {
        "saved_version_page": context["saved_version_url"],
        "notebook_page": context["notebook_url"],
        "version_pinned_script_download_candidate": "https://www.kaggle.com/kernels/scriptcontent/373881939/download",
    }
    expected_notebook = json.loads((ROOT / "revised_export/preparation/M5_Kaggle_Preparation_Revised.ipynb").read_text())
    expected_code = ["".join(c["source"]) for c in expected_notebook["cells"] if c["cell_type"] == "code"]

    def retrieve(item):
        name, url = item
        result = {"url": url, "started_at_utc": now(), "authenticated": False, "read_only": True}
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 M5-Artifact-Audit"})
        body = None
        try:
            with urllib.request.urlopen(req, timeout=25) as response:
                result.update(http_status=response.status, final_url=response.geturl(),
                    content_type=response.headers.get("Content-Type"), content_disposition=response.headers.get("Content-Disposition"))
                body = response.read(8 * 1024 * 1024 + 1)
        except urllib.error.HTTPError as error:
            result.update(http_status=error.code, final_url=error.geturl(), error=str(error))
            body = error.read(8 * 1024 * 1024 + 1)
        except Exception as error:
            result.update(http_status=None, error=f"{type(error).__name__}: {error}")
        if body is not None:
            result["truncated"] = len(body) > 8 * 1024 * 1024
            body = body[:8 * 1024 * 1024]
            path = destination / (name + ".response")
            with path.open("xb") as file:
                file.write(body)
            result.update(body_file=str(path.relative_to(ROOT)), bytes=len(body), SHA256=hashlib.sha256(body).hexdigest(),
                contains_run_id=context["revised_run_id"].encode() in body,
                contains_supplied_version_id=b"373881939" in body)
            try:
                notebook = json.loads(body)
                if isinstance(notebook, dict) and notebook.get("nbformat") == 4:
                    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
                    output_bytes = json.dumps([c.get("outputs", []) for c in notebook["cells"] if c["cell_type"] == "code"]).encode()
                    result.update(notebook_JSON=True, code_cells=len(code), code_matches_prepared_revision=code == expected_code,
                        output_contains_run_id=context["revised_run_id"].encode() in output_bytes,
                        output_contains_source_archive_SHA256=b"1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd" in output_bytes,
                        output_contains_lock_SHA256=b"6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d" in output_bytes)
            except (ValueError, TypeError, KeyError):
                result["notebook_JSON"] = False
        result["completed_at_utc"] = now()
        return name, result

    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = dict(pool.map(retrieve, requests.items()))
    # Candidate-route success still needs independent provider/version review.
    # Retain all observations; do not turn a slug/latest page or reflected ID
    # into a saved-version association automatically.
    result = {"scope": "READ_ONLY_SAVED_VERSION_ASSOCIATION_INVESTIGATION", "recorded_at_utc": now(),
        "run_id": context["revised_run_id"], "user_supplied_saved_version_global_id": 373881939,
        "responses": responses, "version_run_relationship": "PENDING_INDEPENDENT_PROVIDER_EVIDENCE_REVIEW",
        "provider_session_restart_independently_verified": False,
        "scientific_release_status": "PENDING", "official_execution_performed": False}
    with (destination / "retrieval_manifest.json").open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({"evidence": str((destination / "retrieval_manifest.json").relative_to(ROOT)),
        "responses": {k: {field: value.get(field) for field in ["http_status", "error", "bytes", "notebook_JSON", "output_contains_run_id"]}
            for k, value in responses.items()}, "version_run_relationship": result["version_run_relationship"]}, indent=2))


if __name__ == "__main__":
    main()
