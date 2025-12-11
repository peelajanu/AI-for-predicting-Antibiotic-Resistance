# data_prep.py
import json
import pandas as pd
from pathlib import Path

CARD_PATH = Path("card-data/card.json")

def extract_from_card_json(card_json):
    """Extract key fields from CARD JSON (which maps ids -> model dicts)."""
    models = []
    for key, model in card_json.items():
        try:
            model_id = model.get("model_id")
            name = model.get("model_name")
            model_type = model.get("model_type")
            aro_name = model.get("ARO_name")
            aro_desc = model.get("ARO_description")

            # Extract resistance mechanism / drug class
            categories = model.get("ARO_category", {})
            drug_classes = []
            mechanisms = []
            for _, cat in categories.items():
                class_name = cat.get("category_aro_class_name")
                if class_name == "Drug Class":
                    drug_classes.append(cat.get("category_aro_name"))
                elif class_name == "Resistance Mechanism":
                    mechanisms.append(cat.get("category_aro_name"))

            # Bit-score parameter
            params = model.get("model_param", {})
            bitscore = None
            if "blastp_bit_score" in params:
                bitscore = params["blastp_bit_score"].get("param_value")

            models.append({
                "model_id": model_id,
                "name": name,
                "type": model_type,
                "ARO_name": aro_name,
                "description": aro_desc,
                "drug_classes": ", ".join(drug_classes),
                "mechanisms": ", ".join(mechanisms),
                "bitscore": bitscore
            })
        except Exception as e:
            print(f"⚠️ Skipping key {key} due to error: {e}")

    if not models:
        raise ValueError("No models extracted — check JSON structure.")

    df = pd.DataFrame(models)
    print(f"✅ Extracted {len(df)} models")
    return df


def main():
    print("📂 Loading card.json...")
    with open(CARD_PATH, "r", encoding="utf-8") as f:
        card_json = json.load(f)

    print("🔍 Extracting data...")
    df = extract_from_card_json(card_json)

    out_path = Path("prepared_card_data.csv")
    df.to_csv(out_path, index=False)
    print(f"💾 Saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
