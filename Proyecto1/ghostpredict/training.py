import io
import json
import time
import platform
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from threadpoolctl import threadpool_limits
from .data import ROOT, DEFAULT_DATA, CAT, features, load_data

SEED = 2026
ART = ROOT / "artifacts"
REPORT = ROOT / "reports"
STAGES = ["basico", "limpieza", "seleccion", "ingenieria"]
CONFIGS = {
    "logistica": [
        {"C": 0.1, "class_weight": None},
        {"C": 1.0, "class_weight": "balanced"},
        {"C": 10.0, "class_weight": "balanced"},
    ],
    "arbol": [
        {"max_depth": 6, "min_samples_leaf": 25, "max_leaf_nodes": 40},
        {"max_depth": 10, "min_samples_leaf": 50, "max_leaf_nodes": 100},
        {"max_depth": 14, "min_samples_leaf": 100, "max_leaf_nodes": 150},
    ],
    "bosque": [
        {"n_estimators": 40, "max_depth": 8, "max_leaf_nodes": 64},
        {"n_estimators": 65, "max_depth": 12, "max_leaf_nodes": 128},
        {"n_estimators": 90, "max_depth": 16, "max_leaf_nodes": 192},
    ],
}


def write_json(path, obj):
    path = ROOT / path if isinstance(path, str) else path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.item() if hasattr(v, "item") else str(v),
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def metrics(y, p, t=0.5):
    pred = np.asarray(p) >= t
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else None,
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "n": len(y),
        "positivos": int(np.sum(y)),
    }


def threshold(y, p):
    values = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(y, p >= t, zero_division=0) for t in values]
    return float(values[int(np.argmax(scores))])


def split(df):
    a, b = next(
        GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=SEED).split(
            df, groups=df.partida_id
        )
    )
    v, t = next(
        GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=SEED + 1).split(
            df.iloc[b], groups=df.iloc[b].partida_id
        )
    )
    return a, b[v], b[t]


def pipeline(x, model, params, select=False):
    cats = [c for c in x if c in CAT]
    nums = [c for c in x if c not in cats]
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                nums,
            ),
            (
                "cat",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="most_frequent", keep_empty_features=True
                            ),
                        ),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cats,
            ),
        ],
        verbose_feature_names_out=False,
    )
    cls = {
        "logistica": lambda: LogisticRegression(
            max_iter=1500,
            random_state=SEED,
            alpha=1 / params["C"],
            class_weight=params["class_weight"],
        ),
        "arbol": lambda: DecisionTreeClassifier(random_state=SEED, **params),
        "bosque": lambda: RandomForestClassifier(random_state=SEED, n_jobs=2, **params),
    }[model]()
    return Pipeline(
        [
            ("pre", pre),
            (
                "select",
                SelectPercentile(f_classif, percentile=60) if select else "passthrough",
            ),
            ("model", cls),
        ]
    )


def eda(df, maze, idx, audit):
    train = df.iloc[idx]
    f = features(train, maze)
    nums = f.select_dtypes(include="number")
    hists = {}
    for c in nums:
        vals = nums[c].dropna()
        counts, edges = np.histogram(vals, bins=15)
        hists[c] = {"counts": counts.tolist(), "edges": edges.tolist()}

    def group(c):
        g = train.groupby(c).pierde_vida.agg(["count", "mean", "sum"]).reset_index()
        return json.loads(g.to_json(orient="records"))

    corr = nums.corr().round(3).replace([np.inf, -np.inf], np.nan)
    byclass = (
        f.assign(pierde_vida=train.pierde_vida)
        .groupby("pierde_vida")
        .mean(numeric_only=True)
        .round(3)
    )
    out = {
        "ambito": "Solo entrenamiento (70% de partidas).",
        "estados": len(train),
        "partidas": int(train.partida_id.nunique()),
        "clases": {
            str(int(k)): int(v) for k, v in train.pierde_vida.value_counts().items()
        },
        "por_mapa": group("mapa_id"),
        "por_estrategia": group("estrategia"),
        "descriptivas": json.loads(nums.describe().round(3).to_json()),
        "histogramas": hists,
        "correlaciones": json.loads(corr.to_json()),
        "por_clase": json.loads(byclass.to_json()),
        "categorias": {
            c: {str(k): int(v) for k, v in f[c].value_counts(dropna=False).items()}
            for c in CAT
        },
        "auditoria": audit,
    }
    write_json(REPORT / "eda.json", out)
    return out


@threadpool_limits.wrap(limits=2)
def train_all(folder=DEFAULT_DATA, progress=lambda msg: None, preferred="auto"):
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    started = time.perf_counter()
    progress("Validando e integrando las fuentes…")
    df, maze, audit, digest = load_data(folder)
    joblib.dump(
        {"df": df, "maze": maze, "audit": audit, "digest": digest},
        ART / "cache.pkl",
        compress=3,
    )
    ti, vi, te = split(df)
    y = df.pierde_vida.astype(int)
    groups = df.partida_id
    if (
        len(set(groups.iloc[ti]) & set(groups.iloc[vi]))
        or len(set(groups.iloc[ti]) & set(groups.iloc[te]))
        or len(set(groups.iloc[vi]) & set(groups.iloc[te]))
    ):
        raise AssertionError("Fuga por partida")
    partitions = {
        name: {
            "estados": len(ix),
            "partidas": int(groups.iloc[ix].nunique()),
            "positivos": int(y.iloc[ix].sum()),
        }
        for name, ix in [("entrenamiento", ti), ("validacion", vi), ("prueba", te)]
    }
    pd.concat(
        [
            df.iloc[ix][["partida_id", "turno"]].assign(conjunto=name)
            for name, ix in [("entrenamiento", ti), ("validacion", vi), ("prueba", te)]
        ]
    ).to_csv(REPORT / "particiones.csv", index=False)
    eda(df, maze, ti, audit)
    write_json(REPORT / "auditoria.json", audit)
    pd.DataFrame(audit["variables"]).to_csv(
        REPORT / "limpieza_variables.csv", index=False
    )
    pd.DataFrame(audit["variables_integradas"]).to_csv(
        REPORT / "limpieza_integradas.csv", index=False
    )
    rows = []
    configs = []
    candidates = []
    cv = GroupKFold(n_splits=3)
    for stage in STAGES:
        x = features(df, maze, stage)
        for model in CONFIGS:
            progress(f"{stage} · {model}: ajustando con partidas independientes…")
            search = CONFIGS[model] if stage == "ingenieria" else [CONFIGS[model][0]]
            best = None
            for i, params in enumerate(search):
                progress(
                    f"{stage} · {model} · configuración {i+1}/{len(search)} · CV de 3 folds"
                )
                p = pipeline(x, model, params, stage == "seleccion")
                tick = time.perf_counter()
                # La selección y el preprocesamiento se reajustan dentro de cada fold.
                scores = cross_val_score(
                    p,
                    x.iloc[ti],
                    y.iloc[ti],
                    groups=groups.iloc[ti],
                    cv=cv,
                    scoring="roc_auc",
                    n_jobs=1,
                    error_score="raise",
                )
                record = {
                    "etapa": stage,
                    "modelo": model,
                    "configuracion": i + 1,
                    "parametros": params,
                    "cv_auc": float(scores.mean()),
                    "cv_std": float(scores.std()),
                    "folds": scores.tolist(),
                    "segundos_cv": round(time.perf_counter() - tick, 3),
                }
                configs.append(record)
                write_json(REPORT / "configuraciones.json", configs)
                if best is None or record["cv_auc"] > best[0]:
                    best = (record["cv_auc"], params)
            p = pipeline(x, model, best[1], stage == "seleccion")
            tick = time.perf_counter()
            p.fit(x.iloc[ti], y.iloc[ti])
            fit_time = time.perf_counter() - tick
            prob = p.predict_proba(x.iloc[vi])[:, 1]
            t = threshold(y.iloc[vi], prob)
            met = metrics(y.iloc[vi], prob, t)
            row = {
                "etapa": stage,
                "modelo": model,
                "distancia": "bfs" if stage == "ingenieria" else "registrada",
                "umbral": t,
                "segundos_ajuste": fit_time,
                "cv_auc": best[0],
                **met,
                "parametros": best[1],
            }
            rows.append(row)
            candidates.append(
                (met["f1"], p, stage, "bfs", model, t, x.columns.tolist())
            )
            write_json(REPORT / "comparacion.json", rows)
    # Ablación con las mismas columnas y configuración: solo cambia BFS por Manhattan.
    for model in CONFIGS:
        progress("Comparación Manhattan · " + model)
        chosen = next(
            r for r in rows if r["etapa"] == "ingenieria" and r["modelo"] == model
        )
        x = features(df, maze, "ingenieria", "manhattan")
        p = pipeline(x, model, chosen["parametros"])
        tick = time.perf_counter()
        p.fit(x.iloc[ti], y.iloc[ti])
        prob = p.predict_proba(x.iloc[vi])[:, 1]
        t = threshold(y.iloc[vi], prob)
        met = metrics(y.iloc[vi], prob, t)
        rows.append(
            {
                "etapa": "ingenieria",
                "modelo": model,
                "distancia": "manhattan",
                "umbral": t,
                "segundos_ajuste": time.perf_counter() - tick,
                "cv_auc": None,
                **met,
                "parametros": chosen["parametros"],
            }
        )
        candidates.append(
            (met["f1"], p, "ingenieria", "manhattan", model, t, x.columns.tolist())
        )
    # El contrato de producción calcula distancias desde el editor, por ello
    # solo las variantes de ingeniería comparten exactamente esa transformación.
    eligible = [
        c
        for c in candidates
        if c[2] == "ingenieria" and (preferred == "auto" or c[4] == preferred)
    ]
    score, p, stage, distance, model, t, columns = max(eligible, key=lambda c: c[0])
    progress("Modelo elegido por F1 de validación. Evaluación final en prueba…")
    x = features(df, maze, stage, distance)
    prob = p.predict_proba(x.iloc[te])[:, 1]
    test = metrics(y.iloc[te], prob, t)
    dummy = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(ti), 1)), y.iloc[ti]
    )
    baseprob = dummy.predict_proba(np.zeros((len(te), 1)))[:, 1]
    baseline = metrics(y.iloc[te], baseprob)
    errors = df.iloc[te][
        ["partida_id", "turno", "mapa_id", "estrategia", "pierde_vida"]
    ].copy()
    errors["probabilidad"] = prob
    errors["prediccion"] = (prob >= t).astype(int)
    errors["error"] = np.where(
        errors.pierde_vida.eq(errors.prediccion),
        "acierto",
        np.where(errors.prediccion.eq(1), "falso_positivo", "falso_negativo"),
    )
    errors.to_csv(REPORT / "predicciones_prueba.csv", index=False)
    groups_report = {
        col: [
            {"grupo": str(k), **metrics(sub.pierde_vida, sub.probabilidad, t)}
            for k, sub in errors.groupby(col)
        ]
        for col in ["mapa_id", "estrategia"]
    }
    names = np.asarray(p.named_steps["pre"].get_feature_names_out())
    if stage == "seleccion":
        names = names[p.named_steps["select"].get_support()]
    cls = p.named_steps["model"]
    imp = (
        cls.feature_importances_
        if hasattr(cls, "feature_importances_")
        else np.abs(cls.coef_[0])
    )
    importance = sorted(
        [{"variable": str(n), "importancia": float(i)} for n, i in zip(names, imp)],
        key=lambda r: r["importancia"],
        reverse=True,
    )
    fpr, tpr, _ = roc_curve(y.iloc[te], prob)
    indices = np.linspace(0, len(fpr) - 1, min(80, len(fpr)), dtype=int)
    info = {
        "version": "1.0.0",
        "fecha": datetime.now(timezone.utc).isoformat(),
        "semilla": SEED,
        "dataset_sha256": digest,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "modelo": model,
        "etapa": stage,
        "distancia": distance,
        "umbral": t,
        "criterio": "Máximo F1 de validación entre variantes de ingeniería, compatibles con el editor; configuración por ROC-AUC de CV agrupada (3 folds). Umbral 0.10–0.90, paso 0.01. Prueba reservada hasta selección.",
        "particiones": partitions,
        "validacion_f1": score,
        "prueba": test,
        "base_mayoritaria": baseline,
        "comparacion_validacion": rows,
        "configuraciones": configs,
        "errores_grupos": groups_report,
        "importancias": importance,
        "columnas": columns,
        "roc": {"fpr": fpr[indices].tolist(), "tpr": tpr[indices].tolist()},
        "segundos_totales": time.perf_counter() - started,
    }
    bundle = {
        "pipeline": p,
        "maze": maze,
        "stage": stage,
        "distance": distance,
        "threshold": t,
        "columns": columns,
        "metadata": info,
    }
    tmp = ART / "model.tmp"
    joblib.dump(bundle, tmp, compress=3)
    tmp.replace(ART / "model.joblib")
    write_json(REPORT / "evaluacion.json", info)
    export_rows = []
    for r in rows:
        export_rows.append(
            {k: v for k, v in r.items() if k not in ["confusion", "parametros"]}
        )
    pd.DataFrame(export_rows).to_csv(REPORT / "comparacion.csv", index=False)
    from .reporting import build_pdf

    (REPORT / "GhostPredict_evaluacion.pdf").write_bytes(build_pdf(info))
    progress(f'Completado: {model}, F1 prueba {test["f1"]:.3f}.')
    return info


def predict(bundle, state):
    from .data import validate_state

    clean = validate_state(state, bundle["maze"])
    f = features(clean, bundle["maze"], bundle["stage"], bundle["distance"])[
        bundle["columns"]
    ]
    p = float(bundle["pipeline"].predict_proba(f)[0, 1])
    t = bundle["threshold"]
    return {
        "clase": int(p >= t),
        "probabilidad": p,
        "umbral": t,
        "modelo": bundle["metadata"]["modelo"],
        "etapa": bundle["stage"],
        "caracteristicas": json.loads(f.to_json(orient="records"))[0],
    }


if __name__ == "__main__":
    train_all(progress=lambda m: print(m, flush=True))
