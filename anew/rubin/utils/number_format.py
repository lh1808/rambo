"""Lesbare Zahlen für Report, Log-Texte und Plot-Titel.

Uplift-Kennzahlen (Qini, AUUC, Policy Value, ATE) liegen bei seltenen
Zielereignissen in der Größenordnung 1e-4. Eine feste Zahl an Nachkommastellen
(``.4f``) rundet dann alles auf denselben Wert — „0.0001 vs. 0.0001 (+0.0000)" —
und macht Unterschiede zwischen Modellen unsichtbar.

Die Funktionen hier wählen die Nachkommastellen nach der Größe der Zahl:
mindestens ``sig`` signifikante Stellen, nie weniger als ``min_dec``
Nachkommastellen (größere Werte sehen damit aus wie bisher), weiterhin feste
Dezimalschreibweise (keine Exponenten).

Für Werte, die NEBENEINANDER gelesen werden (Champion vs. Zweitplatzierter,
Spalten einer Tabelle), liefert ``decimals_for`` eine gemeinsame Stellenzahl —
abgeleitet vom betragsgrößten Wert, damit Unterschiede zwischen ähnlich großen
Werten sichtbar werden und die Zahlen bündig untereinander stehen.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

_DASH = "\u2013"


def _ok(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def decimals_for(values: Iterable, sig: int = 3, min_dec: int = 4, max_dec: int = 8) -> int:
    """Gemeinsame Nachkommastellen für eine Gruppe vergleichbarer Werte.

    Maßgeblich ist der betragsgrößte Wert ≠ 0: Er bekommt ``sig`` signifikante
    Stellen. Ohne verwertbare Werte: ``min_dec``."""
    mags = [abs(float(v)) for v in values if _ok(v) and float(v) != 0.0]
    if not mags:
        return min_dec
    need = sig - 1 - int(math.floor(math.log10(max(mags))))
    return max(min_dec, min(max_dec, need))


def fmt_num(v, dec: Optional[int] = None, *, sign: bool = False, sig: int = 3,
            min_dec: int = 4, max_dec: int = 8) -> str:
    """Zahl in fester Dezimalschreibweise.

    ``dec=None``: Stellenzahl aus dem Wert selbst (mind. ``sig`` signifikante
    Stellen). ``dec`` gesetzt: genau diese Stellenzahl (aus ``decimals_for``).
    ``sign=True`` setzt ein Pluszeichen vor positive Werte. Fehlende/nicht
    endliche Werte ergeben einen Gedankenstrich."""
    if not _ok(v):
        return _DASH
    v = float(v)
    if dec is None:
        dec = decimals_for([v], sig=sig, min_dec=min_dec, max_dec=max_dec)
    return f"{v:+.{dec}f}" if sign else f"{v:.{dec}f}"


def fmt_diff(diff, dec: int, *, max_dec: int = 8) -> str:
    """Differenz zweier Werte, die mit ``dec`` Stellen angezeigt werden — mit
    Vorzeichen. Wäre eine von null verschiedene Differenz bei ``dec`` Stellen
    als ±0.000… unsichtbar, bekommt sie so viele Stellen, dass die erste
    signifikante Ziffer erscheint."""
    if not _ok(diff):
        return _DASH
    diff = float(diff)
    if diff != 0.0 and round(diff, dec) == 0.0:
        dec = decimals_for([diff], sig=1, min_dec=dec, max_dec=max_dec)
    return f"{diff:+.{dec}f}"
