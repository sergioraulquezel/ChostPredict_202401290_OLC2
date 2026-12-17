"""Exportación PDF con resultados medidos, sin capturas de tablas."""

import io
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def build_pdf(info):
    out = io.BytesIO()
    doc = SimpleDocTemplate(
        out, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=40, bottomMargin=40
    )
    styles = getSampleStyleSheet()
    flow = []

    def text(s, style="BodyText"):
        flow.extend([Paragraph(str(s), styles[style]), Spacer(1, 10)])

    def table(headers, rows, widths=None):
        data = [
            [Paragraph(str(v), styles["BodyText"]) for v in row]
            for row in [headers] + rows
        ]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2ebd8")),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#d7dfcf")),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        flow.extend([t, Spacer(1, 18)])

    text("GhostPredict | Evaluación de modelos", "Title")
    text(
        "Versión "
        + info["version"]
        + " - "
        + info["fecha"][:10]
        + " - Semilla "
        + str(info["semilla"])
    )
    text(
        "Objetivo: pérdida de al menos una vida en las diez transiciones posteriores al estado observado. Datos sintéticos; alcance educativo."
    )
    text("Modelo activo", "Heading2")
    text(
        f"{info['modelo']} / {info['etapa']} / {info['distancia']}. Umbral: {info['umbral']:.2f}."
    )
    text(info["criterio"])
    table(
        ["Conjunto", "Partidas", "Estados", "Positivos"],
        [
            [k, v["partidas"], v["estados"], v["positivos"]]
            for k, v in info["particiones"].items()
        ],
        [155, 100, 100, 100],
    )
    text("Evaluación final en prueba", "Heading2")
    table(
        ["Métrica", "Modelo final", "Base mayoritaria"],
        [
            [k, f"{info['prueba'][k]:.4f}", f"{info['base_mayoritaria'][k]:.4f}"]
            for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]
        ],
        [155, 150, 150],
    )
    cm = info["prueba"]["confusion"]
    table(
        ["Real / Predicho", "0", "1"], [["0", *cm[0]], ["1", *cm[1]]], [155, 150, 150]
    )
    text(
        "Falso positivo: se alerta sobre una muerte que no ocurre. Falso negativo: se omite una pérdida de vida real. El umbral maximiza F1 de validación; no expresa un costo universal. Las probabilidades no están calibradas."
    )
    flow.append(PageBreak())
    text("Comparaciones en validación", "Heading1")
    text(
        "Las cuatro etapas usan las mismas particiones. Las métricas siguientes son de validación, no del conjunto de prueba."
    )
    table(
        ["Etapa / distancia", "Modelo", "Accuracy", "Recall", "F1", "AUC"],
        [
            [
                r["etapa"] + " / " + r["distancia"],
                r["modelo"],
                *[f"{r[k]:.3f}" for k in ["accuracy", "recall", "f1", "roc_auc"]],
            ]
            for r in info["comparacion_validacion"]
        ],
        [135, 75, 65, 60, 55, 60],
    )
    flow.append(PageBreak())
    text("Análisis de errores e importancia", "Heading1")
    for col, items in info["errores_grupos"].items():
        text(col, "Heading2")
        table(
            ["Grupo", "n", "Precision", "Recall", "F1", "FP", "FN"],
            [
                [
                    r["grupo"],
                    r["n"],
                    f"{r['precision']:.3f}",
                    f"{r['recall']:.3f}",
                    f"{r['f1']:.3f}",
                    r["confusion"][0][1],
                    r["confusion"][1][0],
                ]
                for r in items
            ],
            [105, 55, 70, 65, 65, 45, 45],
        )
    text("Variables principales del modelo", "Heading2")
    table(
        ["Variable", "Importancia / coeficiente absoluto"],
        [[r["variable"], f"{r['importancia']:.5f}"] for r in info["importancias"][:12]],
        [280, 170],
    )
    text("Limitaciones", "Heading2")
    text(
        "No es un simulador ni un agente de movimiento. Los datos provienen de políticas programadas y ventanas temporalmente relacionadas. La partición por partida reduce fuga entre estados; no garantiza generalización a otros simuladores o jugadores humanos. La importancia describe asociación y puede distribuirse entre variables redundantes."
    )
    text(
        "Reproducción: reports/configuraciones.json registra las configuraciones y los tres folds; reports/particiones.csv permite comprobar exclusividad por partida. La inferencia carga artifacts/model.joblib sin reajustar."
    )

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#71807a"))
        canvas.drawString(36, 23, "GhostPredict - Reporte de resultados medidos")
        canvas.drawRightString(A4[0] - 36, 23, str(doc.page))

    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
