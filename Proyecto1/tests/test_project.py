import io
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from app import app
from ghostpredict.data import ROOT, NAMES, features, validate_state
from ghostpredict.training import predict, split


def sample(maze):
    m = maze.maps["M01"]
    s = {
        "mapa_id": "M01",
        "turno": 20,
        "pacman_x": m["inicio_pacman"][0],
        "pacman_y": m["inicio_pacman"][1],
        "direccion": "e",
        "estrategia": "evasivo",
        "vidas": 3,
        "puntuacion": 100,
        "comida_restante": m["comida_inicial"],
        "pildoras_restantes": 4,
        "tiempo_poder": 0,
        "dist_comida": 1,
        "dist_pildora": 6,
        "prob_mov_fantasma": 0.7,
        "agresividad": 0.75,
    }
    for n in NAMES:
        s.update(
            {
                f"ghost_x_{n}": m["inicio_fantasmas"][n][0],
                f"ghost_y_{n}": m["inicio_fantasmas"][n][1],
                f"direccion_fantasma_{n}": "n",
                f"estado_fantasma_{n}": "normal",
            }
        )
    return s


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "artifacts/model.joblib")
        cls.maze = cls.bundle["maze"]
        cls.client = app.test_client()

    def test_prediction_and_persistence(self):
        s = sample(self.maze)
        a = predict(self.bundle, s)
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as d:
            p = Path(d) / "model.joblib"
            joblib.dump(self.bundle, p)
            b = predict(joblib.load(p), s)
        self.assertEqual(a, b)
        self.assertGreaterEqual(a["probabilidad"], 0)
        self.assertLessEqual(a["probabilidad"], 1)
        f = features(
            validate_state(s, self.maze),
            self.maze,
            self.bundle["stage"],
            self.bundle["distance"],
        )[self.bundle["columns"]]
        self.assertAlmostEqual(
            a["probabilidad"], self.bundle["pipeline"].predict_proba(f)[0, 1]
        )

    def test_wall_and_fractional_positions_rejected(self):
        for x, y in [(0, 0), (1.5, 1), (-1, 1)]:
            s = sample(self.maze)
            s.update(pacman_x=x, pacman_y=y)
            r = self.client.post("/api/predict", json=s)
            self.assertEqual(r.status_code, 400)
            self.assertNotIn("probabilidad", r.json)

    def test_required_resource_and_category_validation(self):
        for k, v in [
            ("vidas", 4),
            ("turno", 180),
            ("tiempo_poder", 14),
            ("direccion", "diagonal"),
            ("dist_comida", -1),
            ("comida_restante", 999),
            ("puntuacion", None),
            ("puntuacion", 100000000),
        ]:
            s = sample(self.maze)
            s[k] = v
            self.assertEqual(
                self.client.post("/api/predict", json=s).status_code, 400, k
            )
        s = sample(self.maze)
        s["estado_fantasma_Blinky"] = "vulnerable"
        self.assertEqual(self.client.post("/api/predict", json=s).status_code, 400)

    def test_unknown_ghost_is_not_absent_threat(self):
        f = validate_state(sample(self.maze), self.maze)
        f["estado_fantasma_Blinky"] = np.nan
        x = features(f, self.maze)
        self.assertTrue(x.dist_amenaza.isna().all())
        self.assertTrue(x.sin_amenazas.isna().all())

    def test_only_past_events_integrated(self):
        d = joblib.load(ROOT / "artifacts/cache.pkl")["df"]
        e = pd.read_csv(
            ROOT / "DataSet/GhostPredict_Estudiantes/game_events.csv"
        ).drop_duplicates(["partida_id", "evento_id"])
        for _, r in d.iloc[::10000].iterrows():
            expected = len(
                e[(e.partida_id == r.partida_id) & (e.turno_evento <= r.turno)]
            )
            self.assertEqual(r.eventos_historicos, expected)

    def test_ghosts_can_share_cells_and_no_resource_sentinel(self):
        s = sample(self.maze)
        for n in NAMES:
            s[f"ghost_x_{n}"] = 13
            s[f"ghost_y_{n}"] = 11
        s.update(
            comida_restante=0, dist_comida=-1, pildoras_restantes=0, dist_pildora=-1
        )
        self.assertEqual(self.client.post("/api/predict", json=s).status_code, 200)

    def test_bfs_respects_walls(self):
        found = False
        for (k, a), ds in self.maze.dist.items():
            for b, d in ds.items():
                man = abs(a[0] - b[0]) + abs(a[1] - b[1])
                self.assertGreaterEqual(d, man)
                if d > man:
                    found = True
        self.assertTrue(found)

    def test_no_leakage_and_partition_exclusivity(self):
        data = joblib.load(ROOT / "artifacts/cache.pkl")
        df = data["df"]
        a, b, c = split(df)
        ids = [set(df.iloc[ix].partida_id) for ix in (a, b, c)]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        self.assertFalse(df.duplicated(["partida_id", "turno"]).any())
        banned = [
            "partida_id",
            "pierde_vida",
            "resultado_final",
            "puntuacion_final",
            "semilla_simulacion",
            "codigo_sesion",
            "ruido_aleatorio",
            "eventos_historicos",
        ]
        f = features(df.head(30), self.maze)
        self.assertFalse(set(banned) & set(f.columns))
        altered = df.head(30).copy()
        altered["pierde_vida"] = 1 - altered.pierde_vida
        altered["eventos_historicos"] = 99999
        pd.testing.assert_frame_equal(f, features(altered, self.maze))

    def test_endpoints_and_exports(self):
        for url in [
            "/",
            "/static/app.js",
            "/static/style.css",
            "/api/status",
            "/api/data",
            "/api/maps",
            "/api/evaluation",
            "/api/export/comparacion.csv",
            "/api/report.pdf",
        ]:
            with self.client.get(url) as r:
                self.assertEqual(r.status_code, 200, url)
        r = self.client.get("/api/report.pdf")
        self.assertTrue(r.data.startswith(b"%PDF"))

    def test_upload_structure_failure(self):
        r = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"a,b\n1,2"), "games.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r.status_code, 400)
        self.assertIn("Faltan", r.json["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
