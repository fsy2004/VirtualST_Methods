"""Inert sampling help; execution requires a separately approved exact config SHA."""
from __future__ import annotations

import argparse
import json
import os
import sys
from time import perf_counter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-actual", action="store_true",
                        help="Consume one exact-pinned invocation; failures cannot retry.")
    parser.add_argument("--config", help="Separately approved sampling release JSON.")
    parser.add_argument("--expected-config-sha256", help="Approved SHA256 of those exact bytes.")
    args = parser.parse_args(argv)
    if not args.execute_actual:
        if args.config or args.expected_config_sha256:
            parser.error("Configuration arguments require --execute-actual.")
        parser.print_help()
        return 0
    if not args.config or not args.expected_config_sha256:
        parser.error("--execute-actual requires --config and --expected-config-sha256.")
    started = perf_counter()
    from .release import verify_sampling_release, _plain
    try:
        release = verify_sampling_release(args.config, args.expected_config_sha256)
        release.claim_output()
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        from .runner import run_sampling_pilot
        result = run_sampling_pilot(release, invocation_started=started)
        print(json.dumps(_plain({key: result[key] for key in
            ("status", "release_identity", "costs") if key in result}),
            sort_keys=True, allow_nan=False))
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 1
    return 0 if result["status"] == "SAMPLING_ACTUAL_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
