"""
Prepare notebook environment for autoresearch with TorchTPU.
Installs dependencies with TorchTPU and configures Git.

Usage:
    python prepare_notebook.py
"""

import argparse
import os
import subprocess


def main(repo_dir):
    # Determine the absolute repository directory
    current_repo_dir = os.path.abspath(repo_dir)

    print("Synchronizing dependencies with TorchTPU using uv...")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--system",
            ".",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            "--index-strategy",
            "unsafe-best-match",
        ],
        cwd=current_repo_dir,
        check=True,
    )

    # Configure Git
    print("Configuring Git bot identity...")
    subprocess.run(
        ["git", "config", "user.email", "autoresearch@colab"],
        capture_output=True,
        cwd=current_repo_dir,
        check=False,
    )
    subprocess.run(
        ["git", "config", "user.name", "AutoResearch Bot"],
        capture_output=True,
        cwd=current_repo_dir,
        check=False,
    )

    # Use GITHUB_TOKEN from current environment if it exists
    token_to_use = os.environ.get("GITHUB_TOKEN")

    if token_to_use:
        print("Setting up GitHub authentication...")
        subprocess.run(
            [
                "git",
                "config",
                "credential.helper",
                '!f() { echo "username=x-access-token"; echo "password=${GITHUB_TOKEN}"; }; f',
            ],
            capture_output=True,
            cwd=current_repo_dir,
            check=False,
        )
    else:
        print("Skipping GitHub authentication setup (no token provided).")

    print("\n✅ Notebook environment prepared.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the notebook environment")
    parser.add_argument(
        "--repo-dir",
        type=str,
        default="autoresearch_torchTPU",
        help="The directory where the repository is located",
    )
    args = parser.parse_args()

    main(args.repo_dir)
