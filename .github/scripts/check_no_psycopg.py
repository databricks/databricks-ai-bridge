from importlib.metadata import distributions

prohibited = sorted(
    distribution.metadata["Name"]
    for distribution in distributions()
    if distribution.metadata["Name"].lower().startswith("psycopg")
)
if prohibited:
    raise SystemExit(f"Unexpected psycopg distributions: {prohibited}")
