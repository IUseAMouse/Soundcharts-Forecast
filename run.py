"""
Soundcharts Forecast App - Launcher
Double-cliquez sur ce fichier pour lancer l'application.
"""

import subprocess
import sys
from pathlib import Path


def main():
    """Lance l'application Streamlit."""
    # S'assurer qu'on est dans le bon répertoire
    app_dir = Path(__file__).parent
    app_file = app_dir / "src" / "app.py"

    if not app_file.exists():
        print(f"❌ Erreur: {app_file} non trouvé")
        sys.exit(1)

    print("🚀 Lancement de Soundcharts Forecast App...")
    print("   L'application va s'ouvrir dans votre navigateur.")
    print("   Pour arrêter: Ctrl+C")
    print()

    # Lancer Streamlit avec le thème dark
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_file),
                "--server.headless=true",
                "--browser.gatherUsageStats=false",
                "--theme.primaryColor=#6366f1",
                "--theme.backgroundColor=#0f0f0f",
                "--theme.secondaryBackgroundColor=#1a1a1a",
                "--theme.textColor=#ffffff",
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