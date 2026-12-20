"""Print the API's OpenAPI schema as JSON, the source the frontend's TypeScript types are generated from.

python -m app.tools.export_openapi > openapi.json
"""

from __future__ import annotations

import json
import sys

from app.main import create_app


def main() -> int:
    # Building the app touches no disk state: folders and migrations happen only at startup.
    schema = create_app().openapi()
    json.dump(schema, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
