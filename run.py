"""
Soundcharts Forecast App - Launcher
Double-cliquez sur ce fichier pour lancer l'application.
"""

import subprocess
import sys
from pathlib import Path


def main():
    """Lance l'application FastAPI."""
    print("🚀 Lancement de Soundcharts Forecast App...")
    print("   L'application sera disponible sur http://localhost:8000")
    print("   Pour arrêter: Ctrl+C")
    print()

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.main:app",
                "--host", "0.0.0.0",
                "--port", "8000",
                "--reload",
            ],
            check=True,
        )
    except KeyboardInterrupt:
        print("\n👋 Application arrêtée.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Erreur lors du lancement: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()