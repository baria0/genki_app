import os
import sys
import shutil
import subprocess
from pathlib import Path


def run(cmd, check=True, shell=False, env=None):
    print(f"\n[cmd] {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    return subprocess.run(cmd, check=check, shell=shell, env=env)


def is_windows():
    return os.name == "nt"


def venv_python_path(venv_dir: Path) -> Path:
    if is_windows():
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def ensure_ollama_installed():
    if shutil.which("ollama"):
        print("[ok] ollama already found in PATH")
        return

    print("[info] ollama not found, attempting install (best effort)")

    if is_windows():
        winget = shutil.which("winget")
        if winget:
            try:
                run([winget, "install", "-e", "--id", "Ollama.Ollama"], check=True)
                print("[ok] winget install finished, reopen your terminal if ollama is not detected yet")
                return
            except subprocess.CalledProcessError:
                print("[warn] winget install failed")
        print(
            "[manual] Please install Ollama using the official Windows installer from ollama.com/download, "
            "then re-run this script."
        )
        return

    # Linux (Ubuntu)
    curl = shutil.which("curl")
    if not curl:
        print("[manual] curl is required to install Ollama automatically. Install curl, then re-run.")
        return

    try:
        # Official: curl -fsSL https://ollama.com/install.sh | sh
        run('sh -c "curl -fsSL https://ollama.com/install.sh | sh"', check=True, shell=True)
        print("[ok] Ollama install script finished")
    except subprocess.CalledProcessError:
        print(
            "[warn] Ollama install failed. If it complained about permissions, re-run with sudo, for example:\n"
            "  sudo python3 setup_and_run.py\n"
            "Or install Ollama manually, then re-run this script."
        )


def ensure_venv_and_deps(project_dir: Path, venv_dir: Path, requirements: Path):
    if not venv_dir.exists():
        print(f"[info] creating venv at {venv_dir}")
        import venv as venv_module
        venv_module.EnvBuilder(with_pip=True).create(venv_dir)

    py = venv_python_path(venv_dir)
    if not py.exists():
        raise RuntimeError(f"venv python not found at: {py}")

    # Upgrade pip
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"])

    # Install requirements.txt if present
    if requirements.exists():
        run([str(py), "-m", "pip", "install", "-r", str(requirements)])
    else:
        print(f"[warn] {requirements} not found, skipping requirements install")

    # Ensure streamlit is installed (ok if already in requirements)
    run([str(py), "-m", "pip", "install", "streamlit"])


def run_streamlit(project_dir: Path, venv_dir: Path, app_file: Path):
    py = venv_python_path(venv_dir)

    if not app_file.exists():
        raise FileNotFoundError(f"app file not found: {app_file}")

    print("[info] starting streamlit")
    # Equivalent to: streamlit run app.py
    # Cross platform: python -m streamlit run app.py
    run([str(py), "-m", "streamlit", "run", str(app_file)], check=True)


def main():
    project_dir = Path(__file__).resolve().parent
    venv_dir = project_dir / ".venv"
    requirements = project_dir / "requirements.txt"
    app_file = project_dir / "app.py"

    ensure_ollama_installed()
    ensure_venv_and_deps(project_dir, venv_dir, requirements)
    run_streamlit(project_dir, venv_dir, app_file)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[info] stopped by user")
        sys.exit(130)
