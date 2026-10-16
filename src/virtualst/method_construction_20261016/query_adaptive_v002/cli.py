"""Exact-config, one-invocation entry point for adaptive reconstruction."""
from __future__ import annotations

import argparse
import json
from time import perf_counter


def main(argv=None, *, _fixture_root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    try:
        from .release import verify_adaptive_release
        release = verify_adaptive_release(args.config, args.expected_sha256,
                                           fixture_root=_fixture_root)
        release.claim_output()
        from .runner import run_adaptive_development
        result = run_adaptive_development(release, invocation_started=started)
        output = {"status": result["status"],
            "scientific_evidence": result["scientific_evidence"],
            "config_sha256": args.expected_sha256,
            "output_dir": str(release.output_dir),
            "total_wall_seconds": result["costs"]["total_wall_seconds"],
            "fit_object_count": result["costs"]["fit_object_count"]}
    except Exception as error:
        print(json.dumps({"status": "ADAPTIVE_CLI_FAILED_NO_RETRY",
            "error_type": type(error).__name__, "message": str(error)[:512]}))
        return 1
    print(json.dumps(output, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
