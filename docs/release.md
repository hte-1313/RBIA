# Release preparation

1. Create a new GitHub repository and upload the contents of the project root, including `.github` and `.gitignore`. Do not upload a ZIP as the sole repository file.
2. Confirm the repository and PyPI project names, the licence choice, the copyright holder and citation authors. The supplied copyright and citation identify RBIA contributors generically. Replace those with the correct identities before release. Add verified repository URLs to `pyproject.toml` and `CITATION.cff` when available.
3. Enable GitHub Actions and verify CI succeeds on every listed Python version. Enable branch protection and private vulnerability reporting if appropriate. Review or pin third-party Actions to verified commit hashes for a hardened supply chain.
4. Run `python -m pip install -e '.[dev,audit]'`, `ruff check .` and `python -m pytest --cov=rbia --cov-branch --cov-report=term-missing`. Run the optional empirical benchmark with `python -m pip install '.[empirical]'` and `python benchmarks/empirical_audit.py`.
5. Run `python benchmarks/numerical_audit.py`, `python -m build` and `python -m twine check dist/*` in a clean checkout. Install the generated wheel into a fresh environment and run the synthetic example and tests.
6. Verify package name availability at https://pypi.org/ and create the necessary account and project access. Test the upload against TestPyPI before making a production release. Never commit credentials or tokens. Configure a trusted publisher if automating future releases.
7. Tag a reviewed release, for example `v0.1.3`, and publish only after the required checks pass. Add a permanent archive or DOI if desired.

No automated publishing workflow is enabled in this starter repository; nothing will be uploaded to PyPI merely by pushing to GitHub. See https://packaging.python.org/en/latest/tutorials/packaging-projects/ for packaging and distribution guidance.
