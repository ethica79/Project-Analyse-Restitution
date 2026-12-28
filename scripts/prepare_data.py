import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare import (
    SEED,
    build_split_summary,
    load_and_deduplicate,
    split_stratified,
)


def main() -> None:
    raw_path = PROJECT_ROOT / "data" / "McDonald_s_Reviews.csv"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    results_dir = PROJECT_ROOT / "results"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {raw_path}. "
            "Place McDonald_s_Reviews.csv dans data/ avant de lancer ce script."
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df_unique, stats = load_and_deduplicate(raw_path)
    train_df, val_df, test_df = split_stratified(df_unique, seed=SEED)

    # Sauvegarde locale des splits (ignorés par Git via .gitignore)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    # Sauvegarde des résultats de synthèse (versionnés sur Git)
    summary_df = build_split_summary(train_df, val_df, test_df)
    summary_df.to_csv(results_dir / "split_summary.csv", index=False)
    with open(results_dir / "data_prep_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("Préparation terminée avec succès :")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\nRépartition des splits :")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

