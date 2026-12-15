"""Téléchargement des données DVF géolocalisées pour la zone choisie.

Deux sources, toutes deux écrites sous la forme data/raw/dvf_<label>_<commune>.csv :

1. L'index https://files.data.gouv.fr/geo-dvf/latest/csv/ (fichiers par commune) : on garde
   les `n_years` années les plus récentes (2021 → 2025).
2. Les fichiers nationaux listés dans `data.extra_files` de config.yaml (ex. 1er semestre 2026,
   publié seulement sur data.gouv.fr) : le fichier est téléchargé, puis filtré sur la commune.

Les fichiers bruts de Limoges sont versionnés dans le dépôt : ce script ne sert qu'à les
regénérer.

Usage :
    python -m src.download            # télécharge ce qui manque
    python -m src.download --force    # re-télécharge tout
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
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


def extract_commune(national_csv: Path, commune: str, dest: Path) -> int:
    """Filtre un fichier DVF national sur une commune et l'écrit dans `dest`.

    Tout est lu en texte pour réécrire les valeurs à l'identique (zéros initiaux, décimales).
    Renvoie le nombre de lignes gardées.
    """
    morceaux = [
        chunk[chunk["code_commune"] == commune]
        for chunk in pd.read_csv(national_csv, dtype=str, keep_default_na=False, chunksize=500_000)
    ]
    df = pd.concat(morceaux, ignore_index=True)
    if df.empty:
        raise RuntimeError(f"Aucune ligne pour la commune {commune} dans {national_csv.name}")
    df.to_csv(dest, index=False)
    return len(df)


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

    for extra in cfg["data"].get("extra_files", []):
        dest = raw_dir / f"dvf_{extra['label']}_{commune}.csv"
        if dest.exists() and not force:
            print(f"  {dest.name} déjà présent, ignoré")
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                national = Path(tmp_dir) / Path(extra["url"]).name
                print(f"  téléchargement {extra['url']} (fichier national)")
                download_file(extra["url"], national)
                n = extract_commune(national, commune, dest)
            print(f"  -> {dest.name} ({n} lignes pour la commune {commune})")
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
