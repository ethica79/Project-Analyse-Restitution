from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
LABEL_MAP = {"negatif": 0, "neutre": 1, "positif": 2}


def map_stars_to_sentiment(stars: int) -> str:
    if stars <= 2:
        return "negatif"
    if stars == 3:
        return "neutre"
    return "positif"


def load_and_deduplicate(raw_path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(raw_path, encoding="utf-8")
    df.columns = df.columns.str.strip()
    n_raw = len(df)

    # Retirer les textes ou notes manquants / vides
    df = df.dropna(subset=["review", "rating"]).copy()
    df["review"] = df["review"].astype(str)
    df = df[df["review"].str.strip() != ""].copy()
    n_non_empty = len(df)

    # Extraire la note (1 à 5) et convertir en 3 classes
    df["stars"] = df["rating"].astype(str).str.extract(r"(\d+)").astype(int)
    df["sentiment"] = df["stars"].apply(map_stars_to_sentiment)
    df["label"] = df["sentiment"].map(LABEL_MAP)

    # Déduplication stricte avant le découpage (évite toute fuite de données)
    df["_text_norm"] = df["review"].str.strip().str.lower()
    df = (
        df.drop_duplicates(subset=["_text_norm"], keep="first")
        .drop(columns=["_text_norm"])
        .reset_index(drop=True)
    )
    n_unique = len(df)

    cols = [
        "reviewer_id",
        "store_address",
        "review_time",
        "review",
        "stars",
        "sentiment",
        "label",
    ]
    df = df[cols]

    stats = {
        "n_raw": n_raw,
        "n_non_empty": n_non_empty,
        "n_duplicates_removed": n_non_empty - n_unique,
        "n_unique": n_unique,
        "seed": SEED,
    }
    return df, stats


def split_stratified(
    df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["sentiment"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["sentiment"], random_state=seed
    )

    # Vérification anti-fuite : aucun texte normalisé partagé entre splits
    s_train = set(train_df["review"].str.strip().str.lower())
    s_val = set(val_df["review"].str.strip().str.lower())
    s_test = set(test_df["review"].str.strip().str.lower())
    assert len(s_train & s_val) == 0, "Fuite détectée entre train et val"
    assert len(s_train & s_test) == 0, "Fuite détectée entre train et test"
    assert len(s_val & s_test) == 0, "Fuite détectée entre val et test"

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_split_summary(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        vc = part["sentiment"].value_counts()
        total = len(part)
        rows.append(
            {
                "split": name,
                "total": total,
                "negatif": int(vc.get("negatif", 0)),
                "neutre": int(vc.get("neutre", 0)),
                "positif": int(vc.get("positif", 0)),
                "pct_negatif": round(vc.get("negatif", 0) / total * 100, 2),
                "pct_neutre": round(vc.get("neutre", 0) / total * 100, 2),
                "pct_positif": round(vc.get("positif", 0) / total * 100, 2),
            }
        )
    return pd.DataFrame(rows)
