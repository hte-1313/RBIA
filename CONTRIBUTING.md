# Contributing

Install an editable development environment with `python -m pip install -e '.[dev]'`. Run `ruff check .` and `python -m pytest --cov=rbia --cov-report=term-missing` before opening a pull request.

Keep changes narrow and include tests for numerical edge cases, invalid inputs and statistical assumptions. Document changes to public APIs and equations. Use independent reference calculations where possible. Do not present synthetic recovery as external validation. Benchmark performance claims with dimensions, hardware and environment disclosed.

Do not commit raw personal data, credentials, build outputs or generated environments. Contributions are made under the repository licence. For security reports, see SECURITY.md.
