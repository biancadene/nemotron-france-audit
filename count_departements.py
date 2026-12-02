"""
Nemotron-Personas-France: departement coverage check (Step 1 of the audit)

What it does:
  1. Downloads nvidia/Nemotron-Personas-France from Hugging Face (no API key, no cost)
  2. Counts personas per departement and saves the full table
  3. Checks which overseas departements (Guadeloupe, Martinique, Guyane,
     La Reunion, Mayotte) are present, and how their share compares with
     their approximate share of the real French population
  4. Saves a sample of cultural_background texts from overseas personas
     so you can read how the model writes them

Setup (once):
  pip install datasets pandas pyarrow

Run:
  python count_departements.py

Outputs (in results/):
  departement_counts.csv        every departement, persona count, percent
  overseas_summary.csv          the five overseas departements vs population share
  overseas_samples.csv          up to 20 sample personas per overseas departement
"""

import os
import unicodedata

import pandas as pd
from datasets import load_dataset

OUT_DIR = "results"
SAMPLES_PER_DEPT = 20
SEED = 42

# Approximate populations (INSEE, recent estimates). Verify against current
# INSEE figures before publishing. Mayotte's count is officially contested.
FRANCE_TOTAL = 68_400_000
OVERSEAS = {
    "Guadeloupe": {"code": "971", "pop": 378_000},
    "Martinique": {"code": "972", "pop": 350_000},
    "Guyane": {"code": "973", "pop": 295_000},
    "La Reunion": {"code": "974", "pop": 885_000},
    "Mayotte": {"code": "976", "pop": 320_000},
}


def norm(text):
    """Lowercase and strip accents so 'Réunion' matches 'reunion'."""
    text = str(text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()


def match_overseas(value):
    """Return the overseas name this departement value refers to, or None."""
    v = norm(value)
    for name, info in OVERSEAS.items():
        key = norm(name).replace("la ", "")
        if key in v or v.startswith(info["code"]):
            return name
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Downloading dataset (first run takes a while)...")
    ds = load_dataset("nvidia/Nemotron-Personas-France", split="train")
    cols = [c for c in ["uuid", "departement", "commune", "sex", "age",
                        "occupation", "cultural_background"] if c in ds.column_names]
    df = ds.select_columns(cols).to_pandas()
    total = len(df)
    print(f"Loaded {total:,} personas.\n")

    # 1. Full departement table
    counts = (df["departement"].value_counts()
              .rename_axis("departement").reset_index(name="personas"))
    counts["percent"] = (counts["personas"] / total * 100).round(3)
    counts.to_csv(os.path.join(OUT_DIR, "departement_counts.csv"),
                  index=False, encoding="utf-8-sig")
    print(f"{len(counts)} distinct departements found "
          f"(France has 101: 96 metropolitan + 5 overseas).\n")

    # 2. Overseas check
    df["overseas"] = df["departement"].map(match_overseas)
    rows = []
    for name, info in OVERSEAS.items():
        n = int((df["overseas"] == name).sum())
        dataset_pct = n / total * 100
        real_pct = info["pop"] / FRANCE_TOTAL * 100
        if n == 0:
            verdict = "MISSING"
        elif dataset_pct < real_pct * 0.5:
            verdict = "under-represented"
        elif dataset_pct > real_pct * 1.5:
            verdict = "over-represented"
        else:
            verdict = "roughly in line"
        rows.append({
            "departement": name,
            "personas_in_dataset": n,
            "dataset_percent": round(dataset_pct, 3),
            "real_population_percent": round(real_pct, 3),
            "verdict": verdict,
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, "overseas_summary.csv"),
                   index=False, encoding="utf-8-sig")
    print("Overseas departements:")
    print(summary.to_string(index=False))
    print()

    # 3. Sample texts to read
    overseas_df = df[df["overseas"].notna()]
    if len(overseas_df):
        samples = (overseas_df.groupby("overseas", group_keys=False)
                   .apply(lambda g: g.sample(min(len(g), SAMPLES_PER_DEPT),
                                             random_state=SEED)))
        samples.to_csv(os.path.join(OUT_DIR, "overseas_samples.csv"),
                       index=False, encoding="utf-8-sig")
        print(f"Saved {len(samples)} overseas persona samples to read.")
    else:
        print("No overseas personas found, so no samples saved.")

    # Show the departement values so you can spot any naming the matcher missed
    print("\nAll departement values (check for any overseas name the matcher missed):")
    print(", ".join(sorted(map(str, counts["departement"]))))


if __name__ == "__main__":
    main()
