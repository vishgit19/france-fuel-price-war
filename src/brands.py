"""Map raw OpenStreetMap brand / operator / name tags to brand groups.

`unknown` means we cannot say who runs the station. Such stations are never used as rivals, because
some of them may belong to the TotalEnergies network.
"""
import re
import unicodedata

# Order matters: first match wins.
RULES = [
    ("truck_or_gas", r"\bas ?24\b|air liquide|engie|gnvert|\bv gas\b|naturgy|endesa|gaz up|\bgnv\b|vendee energie|\bgeg\b"),
    ("elan", r"\belan\b"),
    ("total", r"^total\b|^total ?energies?\b|\btotal ?(access|contact|energies?)\b"),
    ("intermarche", r"intermarche|mousquetaires|\bnetto\b|\broady\b"),
    ("leclerc", r"leclerc"),
    ("carrefour", r"carrefour|8 a huit|\bproxi\b|\bshopi\b"),
    ("systeme_u", r"systeme u|\b(super|hyper|station|marche) u\b|\bu express\b|^u$|\butile\b"),
    ("other_supermarket", r"auchan|\bcora\b|\bmatch\b|casino|geant|monoprix|\bspar\b|\bbi1\b|\bg20\b|leader price|\baldi\b|\blidl\b|maximarche|coccinelle|atac|colruyt|dats ?24"),
    ("esso_express", r"esso express"),
    ("esso", r"\besso\b"),
    ("avia", r"\bavia\b"),
    ("other_fuel_brand", r"\beni\b|\bagip\b|\bshell\b|\bbp\b|dyneff|\bvito\b|\bgulf\b|\bq8\b|\belf\b|\bmobil\b|\boil\b|rompetrol"),
]
SUPERMARKETS = {"intermarche", "leclerc", "carrefour", "systeme_u", "other_supermarket"}


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def brand_group(brand, name=None, operator=None):
    """Use the brand tag; fall back to operator, then name, only when the brand tag is missing."""
    b = norm(brand)
    for text in ([b] if b else [norm(operator), norm(name)]):
        for group, pattern in RULES:
            if text and re.search(pattern, text):
                return group
    return "independent" if b else "unknown"
