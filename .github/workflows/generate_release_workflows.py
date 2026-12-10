#!/usr/bin/env python3
"""Generate release workflow YAML files for databricks packages."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Package:
    name: str
    working_dir: str | None = None  # None means root level


PACKAGES = [
    Package("databricks-ai-bridge"),
    Package("databricks-langchain", "integrations/langchain"),
    Package("databricks-agentbricks", "integrations/agentbricks"),
    Package("databricks-mcp", "databricks_mcp"),
    Package("databricks-openai", "integrations/openai"),
    Package("databricks-anthropic", "integrations/anthropic"),
    Package("databricks-smolagents", "integrations/smolagents"),
]


def generate_workflow(pkg: Package) -> str:
    """Generate a release workflow YAML for a package."""
    is_root = pkg.working_dir is None
    dist_path = "dist/" if is_root else f"{pkg.working_dir}/dist/"
    # Agent Bricks tags are cut separately; publishing requires a manual dispatch.
    trigger = (
        "  workflow_dispatch:"
        if pkg.name == "databricks-agentbricks"
        else f'  push:\n    tags:\n      - "{pkg.name}-v*"\n  workflow_dispatch:'
    )

    # Build the defaults section for non-root packages
    defaults_section = ""
    if not is_root:
        defaults_section = f"""    defaults:
      run:
        working-directory: {pkg.working_dir}
"""

    # Build packages-dir parameter for non-root packages
    packages_dir_pypi = ""
    packages_dir_testpypi = ""
    if not is_root:
        packages_dir_pypi = f"""
        with:
          packages-dir: {pkg.working_dir}/dist/"""
        packages_dir_testpypi = f"""
          packages-dir: {pkg.working_dir}/dist/"""

    return f"""# GENERATED FILE - DO NOT EDIT DIRECTLY
# Regenerate with: uv run python .github/workflows/generate_release_workflows.py

name: Release {pkg.name}

on:
{trigger}
    inputs:
      production:
        description: "Publish to PyPI? (If unchecked, will publish to TestPyPI)"
        required: true
        default: false
        type: boolean

jobs:
  release:
    if: false  # TEMPORARILY DISABLED - remove this line to re-enable
    runs-on:
      group: databricks-protected-runner-group
      labels: linux-ubuntu-latest

    permissions:
      id-token: write
      contents: write
    environment:
      name: ${{{{ inputs.production && 'pypi' || 'testpypi' }}}}
      url: ${{{{ inputs.production && 'https://pypi.org/p/{pkg.name}' || 'https://test.pypi.org/p/{pkg.name}' }}}}
{defaults_section}    steps:
      - uses: actions/checkout@34e114876b0b11c390a56381ad16ebd13914f8d5

      - uses: actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065
        with:
          python-version: "3.12"

      - name: Install build tools
        run: pip install build==1.2.2

      - name: Verify version matches tag
        id: verify-version
        run: |
          # Get package version from pyproject.toml
          PKG_VERSION=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
          echo "version=$PKG_VERSION" >> $GITHUB_OUTPUT

          # Construct the expected tag name
          TAG_NAME="{pkg.name}-v$PKG_VERSION"

          # Check if the tag exists on GitHub and points to the current commit
          CURRENT_COMMIT=$(git rev-parse HEAD)
          TAG_COMMIT=$(git ls-remote --tags origin "refs/tags/$TAG_NAME" | cut -f1)

          if [ -z "$TAG_COMMIT" ]; then
            echo "Tag $TAG_NAME does not exist on GitHub"
            exit 1
          fi

          if [ "$CURRENT_COMMIT" != "$TAG_COMMIT" ]; then
            echo "Tag $TAG_NAME exists but points to commit $TAG_COMMIT, not current commit $CURRENT_COMMIT"
            exit 1
          fi

          echo "Verified: Tag $TAG_NAME exists and points to current commit $CURRENT_COMMIT"

      - name: Build package
        run: python -m build

      - name: Store the distribution packages
        uses: actions/upload-artifact@330a01c490aca151604b8cf639adc76d48f6c5d4
        with:
          name: dist-{pkg.name}
          path: {dist_path}

      - uses: ncipollo/release-action@339a81892b84b4eeb0f6e744e4574d79d0d9b8dd
        if: inputs.production
        with:
          artifacts: "{dist_path}*.whl,{dist_path}*.tar.gz"
          draft: true
          generateReleaseNotes: true

      - name: Publish to PyPI
        if: inputs.production
        uses: pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086{packages_dir_pypi}

      - name: Publish to Test PyPI
        if: github.event_name == 'push' || !inputs.production
        uses: pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086
        with:
          repository-url: https://test.pypi.org/legacy/{packages_dir_testpypi}

      - name: Wait for package to be available
        run: sleep 10

      - name: Install published package from PyPI
        if: inputs.production
        run: |
          pip install {pkg.name}

      - name: Install published package from Test PyPI
        if: github.event_name == 'push' || !inputs.production
        run: |
          pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple {pkg.name}==${{{{ steps.verify-version.outputs.version }}}}

      - name: Smoke test - verify version
        run: |
          EXPECTED_VERSION=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
          INSTALLED_VERSION=$(python -c "from importlib.metadata import version; print(version('{pkg.name}'))")
          echo "Expected version: $EXPECTED_VERSION"
          echo "Installed version: $INSTALLED_VERSION"
          if [ "$EXPECTED_VERSION" != "$INSTALLED_VERSION" ]; then
            echo "Version mismatch!"
            exit 1
          fi
          echo "Smoke test passed: versions match!"

      - name: Generate package link
        run: |
          VERSION=${{{{ steps.verify-version.outputs.version }}}}
          if [ "${{{{ inputs.production }}}}" == "true" ]; then
            LINK="https://pypi.org/project/{pkg.name}/$VERSION/"
            echo "## :rocket: Package Released" >> $GITHUB_STEP_SUMMARY
            echo "" >> $GITHUB_STEP_SUMMARY
            echo "**{pkg.name} v$VERSION** has been published to PyPI!" >> $GITHUB_STEP_SUMMARY
            echo "" >> $GITHUB_STEP_SUMMARY
            echo ":link: [$LINK]($LINK)" >> $GITHUB_STEP_SUMMARY
          else
            LINK="https://test.pypi.org/project/{pkg.name}/$VERSION/"
            echo "## :test_tube: Package Released to Test PyPI" >> $GITHUB_STEP_SUMMARY
            echo "" >> $GITHUB_STEP_SUMMARY
            echo "**{pkg.name} v$VERSION** has been published to Test PyPI!" >> $GITHUB_STEP_SUMMARY
            echo "" >> $GITHUB_STEP_SUMMARY
            echo ":link: [$LINK]($LINK)" >> $GITHUB_STEP_SUMMARY
          fi
"""


def main():
    script_dir = Path(__file__).parent

    for pkg in PACKAGES:
        workflow_content = generate_workflow(pkg)
        output_file = script_dir / f"release-{pkg.name}.yml"
        output_file.write_text(workflow_content)
        print(f"Generated {output_file.name}")


if __name__ == "__main__":
    main()
