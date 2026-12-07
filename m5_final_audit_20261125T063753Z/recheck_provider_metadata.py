"""Read-only public ref/version checks; exclusive audit evidence, no credentials.

This does not retrieve or launch a Kaggle execution, mutate Git refs, or treat
an accessible notebook page as proof of the version-to-preflight relationship.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request
import uuid

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parent
COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
RUN_ID = "m5_20261125T060904805353Z_a50cfefb4a22"
URLS = {
    "github_main": "https://api.github.com/repos/giaphong207/UET.CS2046_7_Nhom5/git/ref/heads/main",
    "github_Hung": "https://api.github.com/repos/giaphong207/UET.CS2046_7_Nhom5/git/ref/heads/H%C6%B0ng",
    "kaggle_notebook": "https://www.kaggle.com/code/humanormalife/uet-diabetes",
    "kaggle_saved_version": "https://www.kaggle.com/code/humanormalife/uet-diabetes?scriptVersionId=373826547",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    destination = AUDIT / "research_sources" / (
        "final_metadata_recheck_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + uuid.uuid4().hex[:8])
    destination.mkdir(exist_ok=False)

    def fetch(item):
        name, url = item
        result = {"url": url, "observed_at_utc": now(), "authenticated": False}
        request = urllib.request.Request(url, headers={"User-Agent": "M5-Reproducibility-Audit/1.0"})
        body = None
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                result.update(http_status=response.status, final_url=response.geturl())
                body = response.read(4 * 1024 * 1024 + 1)
        except urllib.error.HTTPError as error:
            result.update(http_status=error.code, final_url=error.geturl(), error=str(error))
            body = error.read(4 * 1024 * 1024 + 1)
        except Exception as error:
            result.update(http_status=None, error=f"{type(error).__name__}: {error}")
        if body is not None:
            result["body_truncated"] = len(body) > 4 * 1024 * 1024
            body = body[:4 * 1024 * 1024]
            response_path = destination / (name + ".response")
            with response_path.open("xb") as file:
                file.write(body)
            result.update(response_file=str(response_path.relative_to(AUDIT)),
                response_bytes=len(body), response_sha256=hashlib.sha256(body).hexdigest())
            if name.startswith("github_") and result.get("http_status") == 200:
                try:
                    result["ref_object"] = json.loads(body)["object"]
                except Exception as error:
                    result["parse_error"] = str(error)
            if name.startswith("kaggle_"):
                result["contains_preflight_run_id"] = RUN_ID.encode() in body
                result["contains_supplied_script_version_id"] = b"373826547" in body
                result["page_text_is_not_execution_association_proof"] = True
        return name, result

    git_command = ["git", "-c", "credential.helper=", "ls-remote", "--heads",
        "https://github.com/giaphong207/UET.CS2046_7_Nhom5.git", "refs/heads/main", "refs/heads/Hưng"]

    def git_lookup():
        result = {"command": git_command, "started_at_utc": now(), "read_only": True}
        try:
            completed = subprocess.run(git_command, cwd=PROJECT, text=True,
                capture_output=True, timeout=30,
                env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0"))
            result.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
            result["refs"] = {line.split()[1]: line.split()[0] for line in completed.stdout.splitlines()
                if len(line.split()) == 2}
            result["pinned_Hung_ref_match"] = completed.returncode == 0 and result["refs"].get("refs/heads/Hưng") == COMMIT
        except Exception as error:
            result.update(returncode=None, error=f"{type(error).__name__}: {error}", refs={}, pinned_Hung_ref_match=False)
        result["completed_at_utc"] = now()
        return result

    with ThreadPoolExecutor(max_workers=5) as pool:
        requests = [pool.submit(fetch, item) for item in URLS.items()]
        git_request = pool.submit(git_lookup)
        http_results = dict(future.result() for future in requests)
        git_result = git_request.result()
    result = {"scope": "PUBLIC_READ_ONLY_PROVIDER_METADATA_RECHECK", "completed_at_utc": now(),
        "approved_source_commit": COMMIT, "original_run_id": RUN_ID,
        "git_lookup": git_result, "http_requests": http_results,
        "version_run_relationship": "NOT_INDEPENDENTLY_VERIFIED",
        "session_identifier": None, "image_identifier": None,
        "session_time_limit_seconds": None, "output_quota_bytes": None,
        "official_execution_performed": False}
    output = destination / "metadata_recheck.json"
    with output.open("x") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps({"evidence_path": str(output.relative_to(AUDIT)),
        "git_returncode": git_result["returncode"], "live_refs": git_result["refs"],
        "pinned_Hung_ref_match": git_result["pinned_Hung_ref_match"],
        "http_statuses": {name: value.get("http_status") for name, value in http_results.items()},
        "version_run_relationship": result["version_run_relationship"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
