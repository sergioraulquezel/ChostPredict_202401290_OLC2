from pathlib import Path
from collections import deque
import hashlib
import json
import re
import shutil
import unicodedata
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "DataSet" / "GhostPredict_Estudiantes"
NAMES = ["Blinky", "Pinky", "Inky", "Clyde"]
KEYS = {
    "games": ["partida_id"],
    "pacman_states": ["partida_id", "turno"],
    "ghost_states": ["partida_id", "turno", "fantasma"],
    "game_events": ["partida_id", "evento_id"],
    "game_metadata": ["partida_id"],
}
SCHEMA = {
    "games": "partida_id mapa_id estrategia prob_mov_fantasma agresividad vidas_iniciales turnos_finales puntuacion_final vidas_finales resultado_final semilla_simulacion",
    "pacman_states": "partida_id turno mapa_id pacman_x pacman_y direccion vidas puntuacion comida_restante pildoras_restantes tiempo_poder dist_comida dist_pildora movimientos_validos dist_min_registrada fantasmas_cercanos poder_activo pierde_vida",
    "ghost_states": "partida_id turno fantasma ghost_x ghost_y direccion_fantasma estado_fantasma",
    "game_events": "partida_id turno_evento evento_id evento actor valor",
    "game_metadata": "partida_id tema_visual volumen resolucion control codigo_sesion ruido_aleatorio idioma",
}
CATS = {
    "mapa_id": ["m01", "m02", "m03", "m04", "m05"],
    "estrategia": ["aleatorio", "recolector", "evasivo", "hibrido"],
    "direccion": ["n", "s", "o", "e"],
    "direccion_fantasma": ["n", "s", "o", "e"],
    "fantasma": [x.lower() for x in NAMES],
    "estado_fantasma": ["normal", "vulnerable"],
    "resultado_final": ["derrota", "victoria", "limite"],
    "evento": ["comida", "poder", "fantasma_comido", "muerte", "victoria"],
    "actor": ["pacman"] + [x.lower() for x in NAMES],
    "tema_visual": ["azul", "clasico", "neon"],
    "resolucion": ["720p", "1080p", "1440p"],
    "control": ["teclado", "mando"],
    "idioma": ["es", "en", "pt"],
}
RANGES = {
    "turno": (0, 179),
    "turno_evento": (1, 180),
    "pacman_x": (0, 14),
    "pacman_y": (0, 12),
    "ghost_x": (0, 14),
    "ghost_y": (0, 12),
    "vidas": (1, 3),
    "vidas_iniciales": (3, 3),
    "vidas_finales": (0, 3),
    "turnos_finales": (1, 180),
    "puntuacion": (0, None),
    "puntuacion_final": (0, None),
    "comida_restante": (0, 195),
    "pildoras_restantes": (0, 4),
    "tiempo_poder": (0, 13),
    "dist_comida": (-1, 194),
    "dist_pildora": (-1, 194),
    "movimientos_validos": (1, 4),
    "dist_min_registrada": (0, 194),
    "fantasmas_cercanos": (0, 4),
    "poder_activo": (0, 1),
    "pierde_vida": (0, 1),
    "volumen": (0, 100),
    "ruido_aleatorio": (0, 1),
}


def norm(v):
    return "".join(
        c
        for c in unicodedata.normalize("NFD", str(v).strip().lower())
        if unicodedata.category(c) != "Mn"
    )


def number(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower().replace(",", ".")
    s = re.sub(r"\s*(bloques?|celdas?|turnos?|puntos?)\s*$", "", s)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        return np.nan
    return float(s)


class Mazes:
    def __init__(self, path):
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        self.maps = {m["mapa_id"]: m for m in doc["mapas"]}
        if set(self.maps) != set(f"M0{i}" for i in range(1, 6)):
            raise ValueError("Se requieren los cinco mapas M01–M05.")
        self.dist = {}
        for k, m in self.maps.items():
            rows = m["filas"]
            if len(rows) != 13 or any(len(r) != 15 or set(r) - set("#.") for r in rows):
                raise ValueError("Laberinto inválido: " + k)
            cells = [
                (x, y) for y, r in enumerate(rows) for x, c in enumerate(r) if c == "."
            ]
            initial = {
                tuple(m["inicio_pacman"]),
                *[tuple(p) for p in m["inicio_fantasmas"].values()],
                *[tuple(p) for p in m["pildoras"]],
            }
            m["comida_inicial"] = len(set(cells) - initial)
            for a in cells:
                d = {a: 0}
                q = deque([a])
                while q:
                    x, y = q.popleft()
                    for b in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]:
                        if b not in d and self.walk(k, *b):
                            d[b] = d[(x, y)] + 1
                            q.append(b)
                if len(d) != len(cells):
                    raise ValueError("Mapa desconectado: " + k)
                self.dist[(k, a)] = d

    def walk(self, k, x, y):
        try:
            return (
                pd.notna(x)
                and pd.notna(y)
                and int(x) == x
                and int(y) == y
                and 0 <= x < 15
                and 0 <= y < 13
                and self.maps[k]["filas"][int(y)][int(x)] == "."
            )
        except (KeyError, TypeError, ValueError):
            return False

    def bfs(self, k, a, b):
        return self.dist.get((k, tuple(a)), {}).get(tuple(b), np.nan)

    def neighbors(self, k, x, y):
        return (
            sum(
                self.walk(k, x + dx, y + dy)
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]
            )
            if self.walk(k, x, y)
            else np.nan
        )


def snapshot(folder):
    files = [folder / (n + ".csv") for n in KEYS] + [folder / "maze_layouts.json"]
    if any(not p.is_file() for p in files):
        raise ValueError("Faltan archivos CSV o maze_layouts.json del paquete.")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    dest = ROOT / "artifacts" / "originals" / digest
    dest.mkdir(parents=True, exist_ok=True)
    for p in files:
        if not (dest / p.name).exists():
            shutil.copy2(p, dest / p.name)
    (dest / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return digest


def load_data(folder=DEFAULT_DATA):
    folder = Path(folder)
    digest = snapshot(folder)
    maze = Mazes(folder / "maze_layouts.json")
    tables = {}
    audit = {}
    variables = []
    for name, keys in KEYS.items():
        raw = pd.read_csv(folder / (name + ".csv"), dtype=str, encoding="utf-8-sig")
        missing = set(SCHEMA[name].split()) - set(raw.columns)
        if missing:
            raise ValueError(f"{name}: faltan columnas {sorted(missing)}")
        df = raw.copy()
        for c in df:
            if c in CATS:
                df[c] = df[c].map(norm)
                if c.startswith("direccion"):
                    df[c] = df[c].replace(
                        {
                            "north": "n",
                            "south": "s",
                            "west": "o",
                            "east": "e",
                            "w": "o",
                            "norte": "n",
                            "sur": "s",
                            "oeste": "o",
                            "este": "e",
                        }
                    )
                df[c] = df[c].where(df[c].isin(CATS[c]))
                if c == "mapa_id":
                    df[c] = df[c].str.upper()
                if c == "fantasma":
                    df[c] = df[c].str.title()
            else:
                df[c] = df[c].map(number)
                if c in RANGES:
                    lo, hi = RANGES[c]
                    valid = df[c].ge(lo)
                    if hi is not None:
                        valid &= df[c].le(hi)
                    if c != "ruido_aleatorio":
                        valid &= df[c].mod(1).eq(0)
                    else:
                        valid &= df[c].lt(1)
                    df[c] = df[c].where(valid)
                if c in ("prob_mov_fantasma", "agresividad"):
                    allowed = (
                        [0.5, 0.7, 0.9]
                        if c == "prob_mov_fantasma"
                        else [0.55, 0.75, 0.95]
                    )
                    df[c] = df[c].where(df[c].isin(allowed))
                if c in ("partida_id", "evento_id", "codigo_sesion"):
                    df[c] = df[c].where(df[c].ge(1) & df[c].mod(1).eq(0))
                if c in ("puntuacion", "puntuacion_final"):
                    turn = "turno" if c == "puntuacion" else "turnos_finales"
                    # Cota conservadora: cuatro fantasmas (800), poder (50), comida (10).
                    # No confundir un extremo plausible con 100 millones de puntos alterados.
                    bound = df[turn].fillna(180) * 860
                    df[c] = df[c].where(df[c].le(bound))
                if c == "codigo_sesion":
                    df[c] = df[c].where(df[c].between(100000, 999999))
                if c == "valor":
                    allowed = df["evento"].map(
                        {
                            "comida": 10,
                            "poder": 50,
                            "fantasma_comido": 200,
                            "victoria": 0,
                        }
                    )
                    df[c] = df[c].where(
                        df[c].eq(allowed)
                        | (
                            df.evento.eq("muerte")
                            & df[c].between(0, 2)
                            & df[c].mod(1).eq(0)
                        )
                    )
            variables.append(
                {
                    "fuente": name,
                    "variable": c,
                    "tipo_original": str(raw[c].dtype),
                    "nulos_antes": int(raw[c].isna().sum()),
                    "nulos_despues": int(df[c].isna().sum()),
                    "valores_normalizados": int(
                        (
                            raw[c].fillna("").astype(str)
                            != df[c].fillna("").astype(str)
                        ).sum()
                    ),
                }
            )
        valid_keys = df[keys].notna().all(axis=1)
        if name == "pacman_states":
            valid_keys &= df.pierde_vida.notna()
        conflicts = 0
        if name == "pacman_states":
            conflicts = int(df.groupby(keys).pierde_vida.nunique().gt(1).sum())
        if conflicts:
            raise ValueError(
                f"{conflicts} estados tienen etiquetas contradictorias; no se modifican automáticamente."
            )
        df = df.loc[valid_keys].copy()
        duplicates = int(df.duplicated(keys).sum())
        # Preferir la copia con más campos observables válidos, desempate estable.
        df["_quality"] = df.notna().sum(axis=1)
        df = (
            df.sort_values("_quality", ascending=False, kind="stable")
            .drop_duplicates(keys)
            .drop(columns="_quality")
        )
        audit[name] = {
            "filas_antes": len(raw),
            "filas_despues": len(df),
            "duplicados_clave": duplicates,
            "claves_invalidas": int((~valid_keys).sum()),
            "nulos_antes": int(raw.isna().sum().sum()),
            "tipos": {c: str(t) for c, t in raw.dtypes.items()},
        }
        tables[name] = df
    games = tables["games"]
    p = tables["pacman_states"]
    g = tables["ghost_states"]
    audit["referencias"] = {
        "estados_sin_partida": int((~p.partida_id.isin(games.partida_id)).sum()),
        "fantasmas_sin_partida": int((~g.partida_id.isin(games.partida_id)).sum()),
        "eventos_sin_partida": int(
            (~tables["game_events"].partida_id.isin(games.partida_id)).sum()
        ),
        "metadata_sin_partida": int(
            (~tables["game_metadata"].partida_id.isin(games.partida_id)).sum()
        ),
    }
    p = p[p.partida_id.isin(games.partida_id)].copy()
    merged = p.merge(
        games[
            ["partida_id", "mapa_id", "estrategia", "prob_mov_fantasma", "agresividad"]
        ],
        on="partida_id",
        suffixes=("", "_game"),
        validate="many_to_one",
    )
    audit["mapas_discrepantes"] = int(
        (
            merged.mapa_id.notna()
            & merged.mapa_id_game.notna()
            & merged.mapa_id.ne(merged.mapa_id_game)
        ).sum()
    )
    merged["mapa_id"] = merged.mapa_id_game.combine_first(merged.mapa_id)
    merged = merged.drop(columns="mapa_id_game")
    # Una fila por fantasma antes del pivote: nunca se cruzan eventos con fantasmas.
    wide = g.set_index(["partida_id", "turno", "fantasma"])[
        ["ghost_x", "ghost_y", "direccion_fantasma", "estado_fantasma"]
    ].unstack("fantasma")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    merged = merged.merge(
        wide, on=["partida_id", "turno"], how="left", validate="one_to_one"
    )
    audit["estados_fantasmas_incompletos"] = int(
        merged[[f"ghost_x_{n}" for n in NAMES]].isna().any(axis=1).sum()
    )
    audit["fantasmas_sin_estado"] = int(
        (
            ~pd.MultiIndex.from_frame(g[["partida_id", "turno"]]).isin(
                pd.MultiIndex.from_frame(p[["partida_id", "turno"]])
            )
        ).sum()
    )
    for prefix in ["pacman"] + NAMES:
        x, y = (
            ("pacman_x", "pacman_y")
            if prefix == "pacman"
            else (f"ghost_x_{prefix}", f"ghost_y_{prefix}")
        )
        valid = np.array(
            [
                maze.walk(k, a, b)
                for k, a, b in zip(merged.mapa_id, merged[x], merged[y])
            ]
        )
        audit["coordenadas_invalidas_" + prefix] = int((~valid).sum())
        merged.loc[~valid, [x, y]] = np.nan
    before = len(merged)
    merged = merged[merged.mapa_id.isin(maze.maps)].copy()
    audit["descartados_sin_mapa"] = before - len(merged)
    # merge_asof: solo eventos ya ocurridos, agregados por turno y partida.
    ev = tables["game_events"].dropna(subset=["turno_evento", "evento"]).copy()
    counts = (
        ev.groupby(["partida_id", "turno_evento"])
        .size()
        .rename("eventos_t")
        .reset_index()
    )
    counts["eventos_historicos"] = counts.groupby("partida_id").eventos_t.cumsum()
    merged = pd.merge_asof(
        merged.sort_values("turno"),
        counts.sort_values("turno_evento")[
            ["partida_id", "turno_evento", "eventos_historicos"]
        ],
        left_on="turno",
        right_on="turno_evento",
        by="partida_id",
        direction="backward",
    )
    merged["eventos_historicos"] = merged.eventos_historicos.fillna(0)
    merged = (
        merged.drop(columns="turno_evento")
        .sort_values(["partida_id", "turno"])
        .reset_index(drop=True)
    )
    # Metadatos integrados 1:1, excluidos explícitamente de los predictores.
    merged = merged.merge(
        tables["game_metadata"], on="partida_id", how="left", validate="many_to_one"
    )
    audit["estados_conservados"] = len(merged)
    audit["variables"] = variables
    clean = features(merged, maze, "ingenieria")
    audit["variables_integradas"] = [
        {
            "variable": c,
            "nulos_antes": int(merged[c].isna().sum()) if c in merged else None,
            "nulos_despues": int(clean[c].isna().sum()),
            "recalculados_o_invalidados": (
                int(
                    (
                        merged[c].fillna("__missing__").astype(str)
                        != clean[c].fillna("__missing__").astype(str)
                    ).sum()
                )
                if c in merged
                else len(clean)
            ),
        }
        for c in clean
    ]
    return merged, maze, audit, digest


BASIC_NUM = [
    "turno",
    "pacman_x",
    "pacman_y",
    "vidas",
    "puntuacion",
    "comida_restante",
    "pildoras_restantes",
    "tiempo_poder",
    "dist_comida",
    "dist_pildora",
    "movimientos_validos",
    "dist_min_registrada",
    "fantasmas_cercanos",
    "poder_activo",
    "prob_mov_fantasma",
    "agresividad",
] + [f"{c}_{n}" for n in NAMES for c in ["ghost_x", "ghost_y"]]
CAT = ["mapa_id", "direccion", "estrategia"] + [
    f"{c}_{n}" for n in NAMES for c in ["direccion_fantasma", "estado_fantasma"]
]


def features(frame, maze, stage="ingenieria", distance="bfs"):
    f = frame[BASIC_NUM + CAT].copy()
    for c in CAT:
        f[c] = f[c].where(f[c].notna(), np.nan).astype(object)
    if stage != "basico":
        f["movimientos_validos"] = [
            maze.neighbors(k, x, y)
            for k, x, y in zip(f.mapa_id, f.pacman_x, f.pacman_y)
        ]
        f["poder_activo"] = (
            f.tiempo_poder.gt(0).where(f.tiempo_poder.notna()).astype(float)
        )
        caps = f.mapa_id.map({k: m["comida_inicial"] for k, m in maze.maps.items()})
        f["comida_restante"] = f.comida_restante.where(f.comida_restante.le(caps))
        for resource in ["comida", "pildora"]:
            count = "comida_restante" if resource == "comida" else "pildoras_restantes"
            f["dist_" + resource] = f["dist_" + resource].where(
                ~(
                    (f[count].eq(0) & f["dist_" + resource].ne(-1))
                    | (f[count].gt(0) & f["dist_" + resource].eq(-1))
                )
            )
    if stage == "ingenieria":
        distances = []
        threats = []
        vulnerable = []
        for n in NAMES:
            gx, gy = f[f"ghost_x_{n}"], f[f"ghost_y_{n}"]
            d = (
                pd.Series(
                    [
                        maze.bfs(k, (x, y), (a, b))
                        for k, x, y, a, b in zip(
                            f.mapa_id, f.pacman_x, f.pacman_y, gx, gy
                        )
                    ],
                    index=f.index,
                )
                if distance == "bfs"
                else (f.pacman_x - gx).abs() + (f.pacman_y - gy).abs()
            )
            f["dist_" + n] = d
            distances.append(d)
            threats.append(d.where(f[f"estado_fantasma_{n}"].eq("normal")))
            vulnerable.append(d.where(f[f"estado_fantasma_{n}"].eq("vulnerable")))
        all_d = pd.concat(distances, axis=1)
        th = pd.concat(threats, axis=1)
        vu = pd.concat(vulnerable, axis=1)
        f["dist_min_registrada"] = all_d.min(axis=1)
        f["fantasmas_cercanos"] = (
            all_d.le(4).sum(axis=1).where(all_d.notna().all(axis=1))
        )
        # 195 es mayor que cualquier camino simple del tablero, distinto de distancia cero.
        known = all_d.notna().all(axis=1) & f[
            [f"estado_fantasma_{n}" for n in NAMES]
        ].notna().all(axis=1)
        f["dist_amenaza"] = th.min(axis=1).fillna(195).where(known)
        f["dist_vulnerable"] = vu.min(axis=1).fillna(195).where(known)
        f["amenazas_cerca"] = th.le(4).sum(axis=1).where(known)
        f["sin_amenazas"] = (
            (
                pd.concat(
                    [f[f"estado_fantasma_{n}"].eq("normal") for n in NAMES], axis=1
                ).sum(axis=1)
                == 0
            )
            .astype(float)
            .where(known)
        )
        f["proporcion_comida"] = f.comida_restante / f.mapa_id.map(
            {k: m["comida_inicial"] for k, m in maze.maps.items()}
        )
        f["callejon"] = f.movimientos_validos.eq(1).astype(int)
        f["sin_comida"] = f.comida_restante.eq(0).astype(int)
        f["sin_pildoras"] = f.pildoras_restantes.eq(0).astype(int)
    return f


def validate_state(s, maze):
    if not isinstance(s, dict):
        raise ValueError("El estado debe ser un objeto JSON.")
    k = s.get("mapa_id")
    if k not in maze.maps:
        raise ValueError("Seleccione un mapa M01–M05.")
    out = dict(s)
    required = [
        c
        for c in BASIC_NUM
        if c
        not in [
            "movimientos_validos",
            "dist_min_registrada",
            "fantasmas_cercanos",
            "poder_activo",
        ]
    ]
    for c in required:
        v = number(s.get(c))
        source = (
            c.split("_Blinky")[0]
            .split("_Pinky")[0]
            .split("_Inky")[0]
            .split("_Clyde")[0]
        )
        if not np.isfinite(v):
            raise ValueError("Campo numérico requerido: " + c)
        lo, hi = RANGES.get(source, (0, 194))
        if c in ["prob_mov_fantasma", "agresividad"]:
            if v not in (
                [0.5, 0.7, 0.9] if c == "prob_mov_fantasma" else [0.55, 0.75, 0.95]
            ):
                raise ValueError("Configuración inválida: " + c)
        elif v < lo or (hi is not None and v > hi) or v % 1:
            raise ValueError("Fuera de rango: " + c)
        out[c] = v
    for c in CAT:
        if c == "mapa_id":
            continue
        source = next(
            (p for p in ["direccion_fantasma", "estado_fantasma"] if c.startswith(p)), c
        )
        v = norm(s.get(c))
        if v not in CATS[source]:
            raise ValueError("Categoría inválida: " + c)
        out[c] = v
    for n in ["pacman"] + NAMES:
        a, b = (
            ("pacman_x", "pacman_y")
            if n == "pacman"
            else (f"ghost_x_{n}", f"ghost_y_{n}")
        )
        if not maze.walk(k, out[a], out[b]):
            raise ValueError("La posición de " + n + " debe ser una celda transitable.")
    if out["comida_restante"] > maze.maps[k]["comida_inicial"]:
        raise ValueError("La comida supera la cantidad inicial del mapa.")
    if out["puntuacion"] > out["turno"] * 860:
        raise ValueError("La puntuación supera el máximo posible para el turno actual.")
    if out["tiempo_poder"] == 0 and any(
        out[f"estado_fantasma_{n}"] == "vulnerable" for n in NAMES
    ):
        raise ValueError(
            "Un fantasma vulnerable requiere turnos de poder mayores que cero."
        )
    for resource, count in [
        ("comida", "comida_restante"),
        ("pildora", "pildoras_restantes"),
    ]:
        d = out["dist_" + resource]
        if (out[count] == 0) != (d == -1):
            raise ValueError(
                "Use distancia -1 solo cuando no queden " + resource + "s."
            )
        if d > max(maze.dist[(k, (out["pacman_x"], out["pacman_y"]))].values()):
            raise ValueError("Distancia a recurso imposible en este mapa.")
    out["movimientos_validos"] = maze.neighbors(k, out["pacman_x"], out["pacman_y"])
    ds = [
        maze.bfs(
            k,
            (out["pacman_x"], out["pacman_y"]),
            (out[f"ghost_x_{n}"], out[f"ghost_y_{n}"]),
        )
        for n in NAMES
    ]
    out["dist_min_registrada"] = min(ds)
    out["fantasmas_cercanos"] = sum(d <= 4 for d in ds)
    out["poder_activo"] = int(out["tiempo_poder"] > 0)
    return pd.DataFrame([out])
