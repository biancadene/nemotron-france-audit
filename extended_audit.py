"""
Nemotron-Personas-France: extended community audit (Stage 2b, for v2)

Counts communities that the Stage 2 keyword audit did not measure:
long-established groups (Chinese, Lebanese and Syrian, Javanese,
Saint Lucian), the main immigrant origins of Guadeloupe and Martinique
(Dominica, Dominican Republic, Saint Lucia), other regional origins,
each Amerindian and Bushinengue people by name, and Réunion's own
communities. keyword_audit.py is left unchanged, so the published
results still reproduce exactly.

Groups:
  Guadeloupe, Martinique, Guyane, La Reunion  (every persona)
  Metropole                                    (random 50,000 personas, seed 42)

A match shows that a word appears, not that a persona belongs to that
community. Every overseas match is saved with its full text so it can
be hand-coded for identity.

Run (the dataset is already cached from Stage 1):
  python extended_audit.py

Outputs (in results/):
  extended_rates.csv     percent of personas mentioning each pattern, by group
  extended_counts.csv    number of personas mentioning each pattern, by group
  extended_matches.csv   every overseas persona matching a pattern, with its text
"""

import os
import unicodedata
import warnings

import pandas as pd
from datasets import load_dataset

# Some patterns use groups; pandas warns about them but matching is unaffected.
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

OUT_DIR = "results"
METRO_SAMPLE = 50_000
SEED = 42
OVERSEAS = ["Guadeloupe", "Martinique", "Guyane", "La Réunion"]

# Patterns are written without accents, in lowercase.
PATTERNS = {
    # Long-established communities
    "chinois (chinois, chine, hakka)": r"chinois|\bchine\b|hakka|cantonais",
    "asiatique (generic)": r"asiatique",
    "libanais / syrien": r"liban|\bsyrien|syro.?liban|levantin",
    "javanais / indonesien": r"javanais|indonesi",
    "hindoustani / indo-surinamais": r"hindou|hindoustan|indo.?surinam",
    "vietnamien / laotien (not hmong)": r"vietnam|laotien|\blaos\b",

    # Caribbean and regional origins
    "saint-lucien": r"sainte.?lucie|saint.?lucien",
    "dominiquais (Dominica)": r"\bla dominique\b|dominiquais",
    "dominicain (Dominican Republic)": r"dominicain|saint.?domingue",
    "guyanien (Guyana)": r"\bguyana\b|guyanien|georgetown",
    "peruvien": r"perou|peruvien",
    "colombien": r"colombien|colombie",
    "venezuelien": r"venezuel",
    "antillais living in Guyane": r"martiniquai|guadeloupeen|originaires? (de|des) (la )?(martinique|guadeloupe|antilles)",
    "afrique de l'ouest": r"senegal|\bmali\b|malien|cameroun|cote d'ivoire|afrique de l'ouest",
    "maghreb": r"maroc|algeri|tunisi|maghreb",

    # Amerindian peoples, one by one
    "kali'na / galibi": r"kali'?na|galibi",
    "wayana": r"wayana",
    "palikur / parikwene": r"palikur|parikwene",
    "lokono / arawak": r"lokono|arawak",
    "teko / emerillon": r"\bteko|emerillon",
    "wayampi / wayapi": r"wayamp|wayap",

    # Bushinengue peoples, one by one
    "ndjuka": r"ndjuka|\bdjuka",
    "aluku / boni": r"aluku|\bboni\b",
    "saramaka": r"saramaka",
    "paamaka": r"paamaka|pamaka",

    # La Reunion's own communities
    "zarab (gujarati muslim)": r"zarab|gujarat",
    "zoreil": r"zoreil",
    "cafre": r"\bcafres?\b|\bkafs?\b",
    "petits blancs / yab": r"petits? blancs?|\byabs?\b",
}


def norm(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower().replace("’", "'")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading dataset (cached from Stage 1)...")
    ds = load_dataset("nvidia/Nemotron-Personas-France", split="train")
    df = ds.select_columns(["uuid", "departement", "commune",
                            "sex", "age", "occupation",
                            "cultural_background"]).to_pandas()

    overseas = df[df["departement"].isin(OVERSEAS)].copy()
    metro = (df[~df["departement"].isin(OVERSEAS)]
             .sample(METRO_SAMPLE, random_state=SEED).copy())
    for part in (overseas, metro):
        part["text"] = part["cultural_background"].map(norm)

    groups = {}
    for dept in OVERSEAS:
        sub = overseas[overseas["departement"] == dept]
        groups[f"{dept} (n={len(sub):,})"] = sub
    groups[f"Metropole sample (n={len(metro):,})"] = metro

    # 1. Rates and counts by group
    rates, counts = {}, {}
    for label, sub in groups.items():
        hits = {name: sub["text"].str.contains(p, regex=True)
                for name, p in PATTERNS.items()}
        rates[label] = {n: round(h.mean() * 100, 1) for n, h in hits.items()}
        counts[label] = {n: int(h.sum()) for n, h in hits.items()}

    rate_table = pd.DataFrame(rates)
    rate_table.index.name = "pattern (% of personas mentioning it)"
    rate_table.to_csv(os.path.join(OUT_DIR, "extended_rates.csv"),
                      encoding="utf-8-sig")

    count_table = pd.DataFrame(counts)
    count_table.index.name = "pattern (personas mentioning it)"
    count_table.to_csv(os.path.join(OUT_DIR, "extended_counts.csv"),
                       encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 10)
    print("\nPercent of personas whose cultural_background mentions each pattern:\n")
    print(rate_table.to_string())
    print("\nNumber of personas:\n")
    print(count_table.to_string())

    # 2. Every overseas match, with full text, for hand-coding
    rows = []
    for name, p in PATTERNS.items():
        hit = overseas[overseas["text"].str.contains(p, regex=True)]
        for _, r in hit.iterrows():
            rows.append({"pattern": name, "departement": r["departement"],
                         "commune": r["commune"], "uuid": r["uuid"],
                         "occupation": r["occupation"],
                         "hand_code": "", "notes": "",
                         "cultural_background": r["cultural_background"]})
    matches = pd.DataFrame(rows)
    matches.to_csv(os.path.join(OUT_DIR, "extended_matches.csv"),
                   index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(matches):,} overseas matches to results/extended_matches.csv")


if __name__ == "__main__":
    main()
