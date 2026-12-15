"""Téléchargement des données DVF géolocalisées pour la zone choisie.

Lit l'index https://files.data.gouv.fr/geo-dvf/latest/csv/, garde les
`n_years` années les plus récentes et télécharge le fichier de la commune
configurée pour chacune : data/raw/dvf_<annee>_<commune>.csv

Usage :
    python -m src.download            # télécharge ce qui manque
    python -m src.download --force    # re-télécharge tout
"""
import argparse
import re
import sys
from pathlib import Path

import requests

from src.config import ROOT, load_config

TIMEOUT = 60


def list_years(base_url: str) -> list[int]:
    """Renvoie les années disponibles dans l'index DVF, triées."""
    resp = requests.get(f"{base_url}/", timeout=TIMEOUT)
    resp.raise_for_status()
    years = {int(y) for y in re.findall(r'href="[^"]*/(\d{4})/"', resp.text)}
    if not years:
        raise RuntimeError(f"Aucune année trouvée dans l'index {base_url}")
    return sorted(years)


def download_file(url: str, dest: Path) -> None:
    """Télécharge `url` vers `dest` en streaming (fichier temporaire puis renommage)."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.rename(dest)


def main(force: bool = False) -> list[Path]:
    cfg = load_config()
    base_url = cfg["data"]["dvf_base_url"].rstrip("/")
    dep = cfg["zone"]["departement"]
    commune = cfg["zone"]["commune"]
    n_years = cfg["data"]["n_years"]
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    years = list_years(base_url)[-n_years:]
    print(f"Zone {cfg['zone']['name']} (commune {commune}, dép. {dep}) — années : {years}")

    paths = []
    for year in years:
        dest = raw_dir / f"dvf_{year}_{commune}.csv"
        if dest.exists() and not force:
            print(f"  {dest.name} déjà présent, ignoré")
        else:
            url = f"{base_url}/{year}/communes/{dep}/{commune}.csv"
            print(f"  téléchargement {url}")
            download_file(url, dest)
            print(f"  -> {dest.name} ({dest.stat().st_size / 1e6:.1f} Mo)")
        paths.append(dest)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-télécharger les fichiers existants")
    args = parser.parse_args()
    try:
        main(force=args.force)
    except requests.RequestException as e:
        sys.exit(f"Erreur de téléchargement : {e}")
