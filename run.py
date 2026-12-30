"""
Soundcharts Forecast App - Launcher
Double-cliquez sur ce fichier pour lancer l'application.
"""

import os
import socket
import threading
import time
import webbrowser

import uvicorn


def open_when_ready(url: str, port: int):
    """Ouvre le navigateur dès que le serveur répond (le démarrage peut être lent)."""
    for _ in range(120):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        except OSError:
            time.sleep(1)
        else:
            webbrowser.open(url)
            return


def main():
    """Lance l'application FastAPI et ouvre le navigateur."""
    # Accessible depuis cette machine seulement : l'application donne accès à la clé Soundcharts.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    url = f"http://localhost:{port}"
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            print(f"L'application est déjà ouverte : {url}")
            webbrowser.open(url)
            return
    print("🚀 Lancement de Soundcharts Forecast App...")
    print(f"   L'application sera disponible sur {url}")
    print("   Pour arrêter: Ctrl+C\n")
    threading.Thread(target=open_when_ready, args=(url, port), daemon=True).start()
    uvicorn.run("src.main:app", host=host, port=port)


if __name__ == "__main__":
    main()
