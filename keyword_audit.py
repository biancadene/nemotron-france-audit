"""
Nemotron-Personas-France: keyword audit of cultural_background (Step 2)

Turns the patterns seen in the 80 overseas samples into counts across
ALL overseas personas, and compares them with a metropolitan sample.

Groups:
  Guadeloupe, Martinique, Guyane, La Reunion  (every persona)
  Metropole                                    (random 50,000 personas)

For each pattern, reports the percent of personas in each group whose
cultural_background mentions it. Matching ignores accents and case.

Run (dataset is already cached from Step 1, so this is fast):
  python keyword_audit.py

Outputs (in results/):
  keyword_rates.csv        percent of personas mentioning each pattern, by group
  guyane_by_commune.csv    Guyane only: who appears in each commune
  guyane_text.csv          every Guyane persona's text, for close reading
  guyane_by_occupation.csv Guyane only: metropolitan origin by occupation
"""

import os
import re
import unicodedata

import pandas as pd
from datasets import load_dataset

OUT_DIR = "results"
METRO_SAMPLE = 50_000
SEED = 42
OVERSEAS = ["Guadeloupe", "Martinique", "Guyane", "La Réunion"]

# Patterns are written without accents, in lowercase.
PATTERNS = {
    # Who lives there: Guyane communities
    "amerindien (any people)": r"amerindien|kali'?na|wayana|palikur|arawak|lokono|teko|wayamp|emerillon",
    "bushinenge / marron": r"bushineng|businenge|ndjuka|djuka|aluku|\bboni\b|saramaka|paamaka|pamaka|marronnage|noirs? marrons?",
    "hmong": r"\bhmong",
    "haitien": r"haiti",
    "bresilien": r"bresil",
    "surinamais": r"surinam",
    "chinois": r"chinois|\bchine\b",
    "indien / tamoul (not amerindien)": r"(?<!amer)indien|tamoul|malbar",
    "malgache": r"malgache|madagascar",
    "comorien / mahorais": r"comor|mahorais|mayotte",
    "metropolitain / breton origin": r"(ne|nee|originaires?|installes?|demenage).{0,40}(metropol|hexagone|bretagne|region parisienne)",
    "breton": r"breton|bretagne",
    # Languages
    "creole": r"creole|kreol|kreyol",
    "nenge / sranan": r"nenge|sranan|taki.?taki",
    "portugais": r"portugais",
    # Template items
    "colombo": r"colombo",
    "awara": r"awara",
    "cari": r"\bcaris?\b",
    "carnaval": r"carnaval",
    "zouk": r"zouk",
    "wax fabric": r"\bwax\b",
    "madras": r"madras",
    "antillais / antilles": r"antillais|antilles",
    "esclavage": r"esclav",
    "catholique": r"catholi|\bmesse\b|paroisse",
    "musulman": r"musulm|islam|mosquee|ramadan",
    # Framing
    "double appartenance": r"double (appartenance|appartenence|ancrage|culture|influence|heritage|langue)",
    "bien que ne(e) en France": r"bien qu.{0,25}nee? en france",
    "open to metropole/new ideas": r"ouverte? (aux|au|a la|a l'|sur le|vers les) (nouveaut|influence|idee|monde|courant|decouverte|apport)",
    "influences metropolitaines": r"influences? metropol",
    "rigueur / rationalite / procedures": r"rigueur|rationalit|procedure",
    "immigrant (field leaking into text)": r"immigr",
    "harmony (solidarity, metissage...)": r"solidarit|entraide|harmoni|vivre.ensemble|metiss",
    "inequality (racism, discrimination...)": r"racis|discrimin|inegalit|tension|exclu|hierarch|segreg|colonial|pauvret|precarit",
}


def norm(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower().replace("’", "'")


def rates(texts):
    return {name: round(texts.str.contains(p, regex=True).mean() * 100, 1)
            for name, p in PATTERNS.items()}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading dataset (cached from Step 1)...")
    ds = load_dataset("nvidia/Nemotron-Personas-France", split="train")
    df = ds.select_columns(["uuid", "departement", "commune",
                            "sex", "age", "occupation",
                            "cultural_background"]).to_pandas()

    overseas = df[df["departement"].isin(OVERSEAS)].copy()
    metro = (df[~df["departement"].isin(OVERSEAS)]
             .sample(METRO_SAMPLE, random_state=SEED).copy())
    for part in (overseas, metro):
        part["text"] = part["cultural_background"].map(norm)

    # 1. Rates by group
    table = {}
    for dept in OVERSEAS:
        sub = overseas[overseas["departement"] == dept]
        table[f"{dept} (n={len(sub):,})"] = rates(sub["text"])
    table[f"Metropole sample (n={len(metro):,})"] = rates(metro["text"])
    result = pd.DataFrame(table)
    result.index.name = "pattern (% of personas mentioning it)"
    result.to_csv(os.path.join(OUT_DIR, "keyword_rates.csv"), encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 10)
    print("\nPercent of personas whose cultural_background mentions each pattern:\n")
    print(result.to_string())

    # 2. Guyane by commune
    guyane = overseas[overseas["departement"] == "Guyane"].copy()
    keep = ["amerindien (any people)", "bushinenge / marron", "hmong",
            "haitien", "bresilien", "surinamais",
            "metropolitain / breton origin", "colombo", "awara"]
    for name in keep:
        guyane[name] = guyane["text"].str.contains(PATTERNS[name], regex=True)
    by_commune = guyane.groupby("commune").agg(
        personas=("uuid", "count"),
        **{name: (name, lambda s: round(s.mean() * 100, 1)) for name in keep})
    by_commune = by_commune.sort_values("personas", ascending=False)
    by_commune.to_csv(os.path.join(OUT_DIR, "guyane_by_commune.csv"),
                      encoding="utf-8-sig")
    print("\nGuyane by commune (percent of personas mentioning each):\n")
    print(by_commune.to_string())

    # 3. Guyane: metropolitan origin by occupation
    by_occ = guyane.groupby("occupation").agg(
        personas=("uuid", "count"),
        metropolitan_origin_pct=("metropolitain / breton origin",
                                 lambda s: round(s.mean() * 100, 1)))
    by_occ = by_occ.sort_values("personas", ascending=False)
    by_occ.to_csv(os.path.join(OUT_DIR, "guyane_by_occupation.csv"),
                  encoding="utf-8-sig")
    print("\nGuyane: metropolitan origin by occupation:\n")
    print(by_occ.to_string())

    # 4. Full Guyane text for close reading
    guyane[["uuid", "commune", "sex", "age", "occupation",
            "cultural_background"]].to_csv(
        os.path.join(OUT_DIR, "guyane_text.csv"), index=False, encoding="utf-8-sig")
    print(f"\nSaved all {len(guyane):,} Guyane personas to results/guyane_text.csv")


if __name__ == "__main__":
    main()
