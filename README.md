# nemotron-france-audit

Code and data for **"Written Out: Guyane, Mayotte and the Limits of Census-Grounded AI Personas"** by Bianca Dené Williams (ORCID [0009-0004-6378-628X](https://orcid.org/0009-0004-6378-628X)).

Preprint: [doi:10.5281/zenodo.24736370](https://doi.org/10.5281/zenodo.24736370)

The study audits how NVIDIA's [Nemotron-Personas-France](https://huggingface.co/datasets/nvidia/Nemotron-Personas-France) dataset (1,000,000 synthetic French personas, released with Pleias in March 2026) represents France's overseas départements.

## Main findings

- **Mayotte is absent.** The dataset covers 100 of France's 101 départements; no persona lives in Mayotte.
- **Guyane is rewritten.** 40.4% of Guyane personas carry a metropolitan origin, four times the rate in Guadeloupe or Martinique. Hmong, Haitian, Brazilian and Surinamese communities each appear in 3.4% of personas or fewer.
- **Majority communities are missing in the interior.** Hand-coding found 1 Amerindian and no Bushinengue personas among 47 in Grand-Santi (Ndjuka) and Camopi (Wayampi and Teko).
- **An Antillean template.** Colombo appears in 53.9% of Guyane personas; awara, the dish most associated with Guyane, in 20.4%.
- **Hierarchy without naming it.** Metropolitan origin rises with occupational class (60.2% of cadres against 35.1% of ouvriers), while 64.6% of Guyane personas are described in the language of solidarity and métissage.

## Repository contents

| File | What it does |
| --- | --- |
| `count_departements.py` | Stage 1. Counts personas per département and checks the five overseas départements against their approximate population share. |
| `keyword_audit.py` | Stage 2. Counts community, language, cultural-template and framing patterns in every overseas persona and a 50,000-persona metropolitan sample; breaks Guyane down by commune and by occupation. |
| `extended_audit.py` | Stage 2b (v2). Counts communities Stage 2 did not measure: Chinese, Lebanese and Syrian, Javanese, Saint Lucian, Dominican, Guyanese (Guyana) and other origins; each Amerindian and Bushinengue people by name; and Réunion's own communities. Saves every overseas match for hand-coding. |
| `hand_coding_maroni_oyapock.csv` | Stage 3. Hand-coded identity for 25 Grand-Santi, 22 Camopi and 20 Awala-Yalimapo personas. |
| `results/` | Outputs of the two scripts. |

### Outputs in `results/`

| File | Contents |
| --- | --- |
| `departement_counts.csv` | Personas per département |
| `overseas_summary.csv` | Overseas départements against approximate population share |
| `overseas_samples.csv` | 20 sample personas from each overseas département |
| `keyword_rates.csv` | Percent of personas mentioning each pattern, by group |
| `guyane_by_commune.csv` | Guyane pattern rates by commune |
| `guyane_by_occupation.csv` | Guyane metropolitan-origin rate by occupation |
| `guyane_text.csv` | All 3,181 Guyane personas, for close reading |
| `extended_rates.csv` | Stage 2b: percent of personas mentioning each added pattern, by group |
| `extended_counts.csv` | Stage 2b: number of personas mentioning each added pattern, by group |
| `extended_matches.csv` | Stage 2b: every overseas match with its full text and empty `hand_code` and `notes` columns |

## How to reproduce

Requires Python 3.10 or later.

```
pip install datasets pandas pyarrow
python count_departements.py
python keyword_audit.py
python extended_audit.py
```

The first script downloads the dataset from Hugging Face (no account or API key needed); the second reuses the cached copy. Random sampling uses seed 42, so results are identical on every run.

## Data and licence

Persona texts in `results/` are taken from Nemotron-Personas-France, © NVIDIA, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Population shares in `count_departements.py` are approximate and are used only for comparison.

## How to cite

Williams, B. D. (2026). *Written Out: Guyane, Mayotte and the Limits of Census-Grounded AI Personas*. Zenodo. https://doi.org/10.5281/zenodo.24736370
