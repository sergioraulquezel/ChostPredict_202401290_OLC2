"""Evalúa un paquete privado con el artefacto guardado, sin fit ni selección."""

import argparse
import json
import joblib
from ghostpredict.data import ROOT, load_data, features
from ghostpredict.training import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("carpeta")
    p.add_argument("--salida", default="reports/privado")
    args = p.parse_args()
    bundle = joblib.load(ROOT / "artifacts/model.joblib")
    df, maze, audit, digest = load_data(args.carpeta)
    if maze.maps != bundle["maze"].maps:
        raise ValueError("Los mapas privados difieren de los mapas del modelo.")
    x = features(df, bundle["maze"], bundle["stage"], bundle["distance"])[
        bundle["columns"]
    ]
    prob = bundle["pipeline"].predict_proba(x)[:, 1]
    out = ROOT / args.salida
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "modelo": bundle["metadata"]["modelo"],
        "umbral": bundle["threshold"],
        "dataset_sha256": digest,
        "metricas": metrics(df.pierde_vida.astype(int), prob, bundle["threshold"]),
    }
    (out / "metricas.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    df[["partida_id", "turno", "pierde_vida"]].assign(
        probabilidad=prob, prediccion=(prob >= bundle["threshold"]).astype(int)
    ).to_csv(out / "predicciones.csv", index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
