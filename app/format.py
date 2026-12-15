"""Mise en forme des nombres à la française (espace fine comme séparateur de milliers, virgule décimale)."""
from datetime import date

ESPACE = " "
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def nombre(x: float, decimales: int = 0) -> str:
    return f"{x:,.{decimales}f}".replace(",", ESPACE).replace(".", ",")


def euros(x: float) -> str:
    return f"{nombre(x)}{ESPACE}€"


def pct(x: float, decimales: int = 1) -> str:
    return f"{nombre(x, decimales)}{ESPACE}%"


def mois_annee(iso: str) -> str:
    d = date.fromisoformat(iso[:10])
    return f"{MOIS[d.month - 1]} {d.year}"


def date_fr(iso: str) -> str:
    d = date.fromisoformat(iso[:10])
    heure = f" à {iso[11:16]}" if len(iso) > 10 else ""
    return f"{d.day:02d}/{d.month:02d}/{d.year}{heure}"
