"""Exercise reader rejection cases against the supplied, offline ecofill image."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


IMAGE = "ecofill@sha256:d372c352fcb70be4b89ec8f79232c79ab043edbaef4048bc695c56e148eeef2a"


def rejection(check, expected):
    try:
        check()
    except ValueError as exc:
        if expected in str(exc):
            return str(exc)
        raise
    raise AssertionError(f"reader accepted a case expected to reject {expected!r}")


def inside(inputs):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ecofill.operation.config import load_config
    from ecofill.v6_application import Application, validate_profile

    cfg = load_config(inputs / "config.json")
    app = Application(cfg)
    sid, = app.doc["targets"]
    view = app.views[sid]
    profile = app.climate.profiles[sid]
    tests = {}
    self_t = copy.deepcopy(view.recipe)
    self_t["donors"]["T"] = sid
    self_t["panels"]["C2"] = ["T"]
    tests["self_T"] = rejection(lambda: validate_profile(sid, self_t, profile), "forbidden or unknown predictor")
    # Keep the qualified climate bytes and all row identities. Change only the
    # declared pointwise ancestry in a copy of the loaded, fitted feature view.
    descendant = copy.copy(view)
    descendant.recipe = copy.deepcopy(view.recipe)
    descendant.recipe["pointwise_ancestors"] = {"E": [sid]}
    tests["target_descendant"] = rejection(lambda: descendant.feature("E", view.s.times), "pointwise ancestry from the target")
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        doc = cfg.to_dict()
        for role, path in app.paths.items():
            doc[role]["path"] = str(path)

        def plan_reject(key, candidate, diagnostic):
            path = work / (key + ".json")
            path.write_text(json.dumps(candidate), encoding="utf-8")
            run = subprocess.run(["ecofill", "plan", "--config", str(path), "--output", str(work / (key + "-plan"))],
                                 capture_output=True, text=True, timeout=90)
            if run.returncode == 0 or json.loads(run.stdout).get("status") != "error":
                raise ValueError(f"{key} did not reject for {diagnostic!r}: {run.stdout} {run.stderr}")
            # The CLI deliberately redacts exception messages. Exercise the same
            # installed loader on the same bytes to verify the rejection reason.
            tests[key] = rejection(lambda: Application(load_config(path)), diagnostic)

        drift = copy.deepcopy(doc)
        drift["context"]["kind"] = "replay"
        plan_reject("wrong_scope", drift, "climate context mismatch")
        drift = copy.deepcopy(doc)
        drift["climate"]["sha256"] = "0" * 64
        plan_reject("wrong_manifest_hash", drift, "input SHA-256 mismatch")
        altered = pq.ParquetFile(app.paths["observations"]).read()
        fit = altered["fit_support"].to_pylist()
        truth = altered["truth_mask"].to_pylist()
        hidden = next(i for i, t in enumerate(truth) if not t)
        fit[hidden] = True
        altered = altered.set_column(altered.schema.get_field_index("fit_support"), "fit_support", pa.array(fit))
        observations = work / "hidden.parquet"
        pq.write_table(altered, observations)
        drift = copy.deepcopy(doc)
        drift["observations"] = {"path": str(observations), "sha256": hashlib.sha256(observations.read_bytes()).hexdigest()}
        plan_reject("hidden_label_as_fit_support", drift, "inconsistent observation truth or fit support")
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        print(json.dumps(inside(args.inputs), indent=2))
        return 0
    script = Path(__file__).resolve()
    cmd = ["docker", "run", "--rm", "--pull=never", "--platform", "linux/amd64", "--network", "none",
           "--read-only", "--tmpfs", "/tmp", "--mount", f"type=bind,src={args.inputs.resolve()},dst=/inputs,readonly",
           "--mount", f"type=bind,src={script},dst=/checks/control.py,readonly", "--entrypoint", "python",
           IMAGE, "-B", "/checks/control.py", "--inputs", "/inputs", "--inside"]
    return subprocess.run(cmd, timeout=360).returncode


if __name__ == "__main__":
    sys.exit(main())
