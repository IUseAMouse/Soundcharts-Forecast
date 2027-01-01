#!/bin/bash
printf '\033]0;Soundcharts Forecast\007'
cd "$(dirname "$0")" || exit 1

# The app goes into this one folder: no Python, no git, no admin rights needed.
APP_HOME="$HOME/Library/Application Support/SoundchartsForecast"
export UV_PROJECT_ENVIRONMENT="$APP_HOME/venv"
export UV_UNMANAGED_INSTALL="$APP_HOME/uv"
UV="$APP_HOME/uv/uv"
# Ignore the Pythons of the Mac: they may be Intel builds or ask for the developer tools.
export UV_PYTHON_PREFERENCE=only-managed
export PYTHONUTF8=1

end() {
    echo
    read -n 1 -s -r -p "Appuyez sur une touche pour continuer..."
    echo
    exit "$1"
}

failed() {
    echo
    echo "L'application n'a pas pu démarrer. Vérifiez votre connexion Internet et relancez run.command."
    echo "Si cela continue, envoyez une photo de cette fenêtre à la personne qui vous a donné l'application."
    end 1
}

if [ ! -f pyproject.toml ]; then
    echo "Le dossier de l'application est incomplet."
    echo "Double-cliquez sur le fichier .zip, puis relancez run.command depuis le dossier extrait."
    end 1
fi

# PyTorch has no build for Intel Macs, nor for macOS 13 and older. Under Rosetta, uname says x86_64.
if [ "$(uname -m)" != arm64 ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != 1 ]; then
    echo "Ce Mac a un processeur Intel : l'application a besoin d'un Mac Apple Silicon (puce M1 ou plus récente)."
    end 1
fi
if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
    echo "L'application a besoin de macOS 14 ou plus récent : faites la mise à jour dans Réglages Système > Général."
    end 1
fi

if [ ! -x "$UV" ]; then
    echo "Première utilisation : installation en cours, gardez cette fenêtre ouverte."
    echo "Cela peut prendre plusieurs minutes selon votre connexion."
    echo
    curl -LsSf https://astral.sh/uv/0.6.3/install.sh | sh
    [ -x "$UV" ] || failed
fi

echo "Vérification de l'installation..."
"$UV" sync --frozen --no-install-project --python 3.12 || failed

"$UV_PROJECT_ENVIRONMENT/bin/python" run.py || failed
end 0
