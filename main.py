"""Launch the local Road Damage Lab Streamlit application."""
from pathlib import Path
import subprocess
import sys


def main():
    entry = Path(__file__).resolve().parent / "application" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(entry), *sys.argv[1:]],
                           cwd=entry.parent.parent)


if __name__ == "__main__":
    sys.exit(main())
