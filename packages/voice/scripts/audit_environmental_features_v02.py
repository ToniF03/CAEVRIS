"""Audit a generated environmental feature manifest."""
from __future__ import annotations
import argparse
import json
from caevris_voice.environmental.features_dataset import audit_features


def main() -> int:
    """Run feature integrity and split-isolation checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_manifest")
    args = parser.parse_args()
    report = audit_features(args.feature_manifest)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
