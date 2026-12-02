"""results/summary.json нәтижелерін курстық жұмыстың HTML файлына енгізеді.

Кестелердегі сандарды қолмен көшіруді болдырмайды — есеп әрқашан
соңғы эксперимент нәтижелерімен сәйкес келеді.

Қолданылуы:
    python update_report.py [--report ../kurstyq-jumys.html]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
DEFAULT_REPORT = ROOT.parent / "kurstyq-jumys.html"

MAIN_ROWS = [
    ("Popularity", "Popularity"),
    ("ItemKNN", "ItemKNN"),
    ("Item2Vec", "Item2Vec"),
    ("BPR-MF", "BPR-MF"),
    ("LightGCN", "LightGCN"),
    ("HyCoMus (CF-only)", "HyCoMus-CFonly"),
    ("HyCoMus (content-only)", "HyCoMus-ContentOnly"),
    ("<b>HyCoMus (толық, BPR)</b>", "HyCoMus"),
    ("HyCoMus (толық, BCE)", "HyCoMus-BCE"),
]
ABLATION_ROWS = [
    ("BPR-MF", "BPR-MF"),
    ("LightGCN", "LightGCN"),
    ("HyCoMus, CF-only", "HyCoMus-CFonly"),
    ("HyCoMus, content-only", "HyCoMus-ContentOnly"),
    ("HyCoMus, толық", "HyCoMus"),
    ("HyCoMus, назар аударусыз (конкатенация)", "HyCoMus-Concat"),
    ("HyCoMus, SSL алдын ала оқытусыз", "HyCoMus-noSSL"),
    ("HyCoMus, d = 32", "HyCoMus-d32"),
    ("HyCoMus, d = 128", "HyCoMus-d128"),
]


def fmt(metric: dict | None, digits: int = 3) -> str:
    if not metric:
        return "—"
    s = f"{metric['mean']:.{digits}f}".replace(".", ",")
    if metric.get("std"):
        s += f" ± {metric['std']:.{digits}f}".replace(".", ",")
    return s


def secs(metric: dict | None) -> str:
    if not metric:
        return "—"
    v = metric["mean"]
    return f"{v:.0f} с" if v < 90 else f"{v / 60:.0f} мин"


def build_main_table(s: dict) -> str:
    head = ("<tr><th>Модель</th><th>HR@10</th><th>NDCG@10</th><th>MRR</th>"
            "<th>Coverage@10</th><th>Оқыту уақыты</th></tr>")
    rows = [head]
    for label, key in MAIN_ROWS:
        m = s.get(key)
        if not m:
            continue
        rows.append(
            f"<tr><td>{label}</td><td>{fmt(m.get('HR@10'))}</td>"
            f"<td>{fmt(m.get('NDCG@10'))}</td><td>{fmt(m.get('MRR'))}</td>"
            f"<td>{fmt(m.get('Coverage@10'))}</td><td>{secs(m.get('seconds'))}</td></tr>")
    return "\n".join(rows)


def build_ablation_table(s: dict) -> str:
    head = ("<tr><th>Конфигурация</th><th>NDCG@10 (жалпы)</th>"
            "<th>NDCG@10 (cold set)</th><th>Novelty@10</th></tr>")
    rows = [head]
    for label, key in ABLATION_ROWS:
        m = s.get(key)
        if not m:
            continue
        rows.append(
            f"<tr><td>{label}</td><td>{fmt(m.get('NDCG@10'))}</td>"
            f"<td>{fmt(m.get('cold_NDCG@10'))}</td>"
            f"<td>{fmt(m.get('Novelty@10'), 2)}</td></tr>")
    return "\n".join(rows)


def replace_table(html: str, caption: str, body: str) -> str:
    """Берілген тақырыбы бар кестенің ішін алмастырады."""
    idx = html.index(caption)
    start = html.rindex("<table>", 0, idx)
    end = html.index("</table>", start)
    return html[:start] + "<table>\n" + body + "\n" + html[end:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.json")
    args = ap.parse_args()

    s = json.loads(args.summary.read_text(encoding="utf-8"))
    html = args.report.read_text(encoding="utf-8")

    html = replace_table(html, "Кесте 6 – Тест бөлігіндегі", build_main_table(s))
    html = replace_table(html, "Кесте 7 – Абляциялық", build_ablation_table(s))

    # Мәтіндегі негізгі сандарды да жаңарту
    best = s.get("HyCoMus", {}).get("NDCG@10", {}).get("mean")
    if best:
        html = re.sub(r"NDCG@10 мәні [0-9],[0-9]{3}",
                      f"NDCG@10 мәні {best:.3f}".replace(".", ","), html, count=1)

    args.report.write_text(html, encoding="utf-8")
    print(f"Есеп жаңартылды: {args.report}")


if __name__ == "__main__":
    main()
