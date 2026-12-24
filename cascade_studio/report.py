"""평가·비용 시각화. 대시보드와 단독 HTML 리포트가 같은 조각을 쓴다."""

from __future__ import annotations

from html import escape
from typing import Any

from cascade_studio.config import PACKAGE_DIR


def usd(value: float | None) -> str:
    if value is None:
        return "없음"
    if value and abs(value) < 0.01:
        return f"${value:.5f}"
    return f"${value:,.2f}"


def pct(value: float | None, digits: int = 1) -> str:
    return "없음" if value is None else f"{value * 100:.{digits}f}%"


def _bar(share: float, tip: str) -> str:
    return f'<span class="bar" data-tip="{escape(tip)}"><i style="width:{max(0.4, min(1.0, share) * 100):.1f}%"></i></span>'


def cost_fragment(sim: dict[str, Any]) -> str:
    rows = [{"label": "Cascade", "cost": sim["total"], "model_label": "아래 세 단계의 합", "saving": None},
            *sim["baselines"]]  # fmt: skip
    top = max(r["cost"] for r in rows) or 1
    body = "".join(
        f'<tr class="{"lead" if r["saving"] is None else ""}"><th scope="row">{escape(r["label"])}'
        f'<small>{escape(r["model_label"])}</small></th><td class="wide">'
        f'{_bar(r["cost"] / top, r["label"] + " " + usd(r["cost"]))}</td><td class="num">{usd(r["cost"])}</td>'
        f'<td class="num">{"" if r["saving"] is None else ("Cascade가 " + pct(abs(r["saving"]), 0) + (" 저렴" if r["saving"] >= 0 else " 비쌈"))}</td></tr>'
        for r in rows
    )
    stages = "".join(
        f'<tr><th scope="row">{escape(s["label"])}<small>{escape(s["model_label"])}</small></th>'
        f'<td class="num">{s["requests"]:,}</td><td class="num">{s["tokens_in"]:,} / {s["tokens_out"]:,}'
        f"<small>{'실측 평균' if s['token_basis'] == 'measured' else '추정'}</small></td>"
        f'<td class="num">{usd(s["unit_cost"])}</td><td class="num">{usd(s["cost"])}</td></tr>'
        for s in sim["stages"]
    )
    assumed = [m for m, basis in sim["image_basis"].items() if basis == "assumed"]
    note = f"단가 확인일 {sim['prices_checked_at']}. "
    if assumed:
        note += f"{', '.join(assumed)}의 이미지 토큰 배수는 공식 문서에 없어 같은 계열 값을 가정했습니다. "
    note += "추론 토큰은 가정값이며, 실제 배치가 20건 이상 돌아오면 실측 평균으로 바뀝니다."
    return (
        f'<div class="figure-head"><strong>{usd(sim["total"])}</strong><span>{sim["input"]["photos"]:,}장 예상 비용, '
        f"1,000장에 {usd(sim['per_photo'] * 1000)}</span></div>"
        f'<table class="bars"><caption>방식별 총비용</caption><tbody>{body}</tbody></table>'
        '<table class="plain"><caption>Cascade 단계별 내역</caption><thead><tr><th>단계</th><th class="num">요청</th>'
        '<th class="num">요청당 입력 / 출력 토큰</th><th class="num">요청당 비용</th><th class="num">비용</th></tr></thead>'
        f'<tbody>{stages}</tbody></table><p class="note">{escape(note)}</p>'
    )


def _reliability_svg(cal: dict[str, Any]) -> str:
    size, pad = 300, 46
    span = size - pad - 14

    def xy(c: float, a: float) -> tuple[float, float]:
        return pad + c * span, 12 + (1 - a) * span

    grid = "".join(
        f'<line x1="{pad}" x2="{pad + span}" y1="{xy(0, t)[1]:.1f}" y2="{xy(0, t)[1]:.1f}" class="grid"/>'
        f'<text x="{pad - 7}" y="{xy(0, t)[1] + 4:.1f}" text-anchor="end">{int(t * 100)}</text>'
        f'<text x="{xy(t, 0)[0]:.1f}" y="{size - pad + 14}" text-anchor="middle">{int(t * 100)}</text>'
        for t in (0, 0.25, 0.5, 0.75, 1)
    )
    top = max((b["n"] for b in cal["bins"]), default=1)
    points = [(xy(b["confidence"], b["accuracy"]), b) for b in cal["bins"]]
    line = " ".join(f"{x:.1f},{y:.1f}" for (x, y), _ in points)
    dots = "".join(
        f'<g data-tip="신뢰도 {pct(b["confidence"], 0)}인 {b["n"]}장의 실제 정답률 {pct(b["accuracy"], 0)}">'
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="transparent"/>'
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{4 + 6 * (b["n"] / top) ** 0.5:.1f}" class="dot"/></g>'
        for (x, y), b in points
    )
    (x0, y0), (x1, y1) = xy(0, 0), xy(1, 1)
    return (
        f'<svg viewBox="0 0 {size} {size}" role="img" aria-label="신뢰도와 실제 정답률 비교">{grid}'
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" class="ideal"/><polyline points="{line}" class="series"/>{dots}'
        f'<text x="{pad + span / 2}" y="{size - 6}" text-anchor="middle">모델이 말한 신뢰도(%)</text></svg>'
    )


def eval_fragment(result: dict[str, Any]) -> str:
    out: list[str] = []
    if result["is_mock"]:
        out.append(
            '<p class="alert">목 모델과 합성 사진으로 만든 결과입니다. 계산이 맞는지 확인하는 용도이며, 실제 모델의 정확도나 '
            "방식 사이의 우열을 뜻하지 않습니다.</p>"
        )
    low, high = result["macro_f1_ci"]
    audit = result["audit"]
    facts = [
        ("Macro-F1", f"{result['macro_f1']:.3f}", f"95% 구간 {low:.3f}~{high:.3f}, 골드 {result['n']}장"),
        ("폴더까지 맞힌 비율", pct(result["folder_accuracy"]), f"카테고리만 보면 {pct(result['accuracy'])}"),
        ("ECE", f"{result['calibration']['ece']:.3f}",
         "0에 가까울수록 신뢰도가 정직함" if result["cv_ece"] is None else f"보정하면 {result['cv_ece']:.3f}(교차검증)"),
        ("장당 비용", usd(result["cost"]["per_photo"]), f"{result['cost']['photos']:,}장 전체 기준"),
        ("자동 확정 비율", pct(result["auto_rate"]), f"그중 정답 {pct(result['auto_accuracy'])}"),
        ("무작위 점검", pct(audit["rate"]) if audit["n"] else "아직 없음",
         f"{audit['n']}장 중 {audit['agreed']}장 일치" if audit["n"] else "검수 화면의 무작위 점검에서 쌓입니다"),
    ]  # fmt: skip
    out.append('<dl class="facts">' + "".join(
        f"<div><dt>{escape(a)}</dt><dd>{escape(b)}</dd><dd class='sub'>{escape(c)}</dd></div>" for a, b, c in facts
    ) + "</dl>")  # fmt: skip

    policies = "".join(
        f'<tr><th scope="row">{escape(p["name"])}</th><td class="num">{p["macro_f1"]:.3f}'
        f'<small>{p["macro_f1_ci"][0]:.3f}~{p["macro_f1_ci"][1]:.3f}</small></td><td class="num">{pct(p["folder_accuracy"])}</td>'
        f'<td class="num">{pct(p["grade_accuracy"])}</td><td class="num">{p["ece"]:.3f}</td>'
        f'<td class="num">{usd(p["cost_per_photo"] * 1000)}</td></tr>'
        for p in result["policies"]
    )
    out.append(
        '<table class="plain"><caption>같은 골드셋에서 본 방식별 비교</caption><thead><tr><th>방식</th>'
        '<th class="num">Macro-F1</th><th class="num">폴더 정답</th><th class="num">컷 등급 정답</th>'
        f'<th class="num">ECE</th><th class="num">1,000장 비용</th></tr></thead><tbody>{policies}</tbody></table>'
    )

    labels, matrix = result["labels"], result["confusion"]
    head = "".join(f'<th scope="col">{escape(x)}</th>' for x in labels)
    rows = []
    for i, name in enumerate(labels):
        support = sum(matrix[i]) or 1
        cells = "".join(
            f'<td style="--v:{v / support:.3f}" class="{"hit" if i == j else ""}{" strong" if v / support > 0.45 else ""}"'
            f' data-tip="정답 {escape(name)} → 예측 {escape(labels[j])}: {v}장">{v or ""}</td>'
            for j, v in enumerate(matrix[i])
        )
        rows.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    out.append(
        '<div class="pair"><div class="scroll"><table class="matrix"><caption>혼동 행렬: 세로가 정답, 가로가 예측</caption>'
        f"<thead><tr><td></td>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"<figure><figcaption>신뢰도 보정: 점선에 가까울수록 정직함</figcaption>{_reliability_svg(result['calibration'])}</figure></div>"
    )
    per_class = "".join(
        f'<tr><th scope="row">{escape(r["label"])}</th><td class="wide">{_bar(r["f1"], r["label"] + " F1 " + format(r["f1"], ".3f"))}</td>'
        f'<td class="num">{r["f1"]:.3f}</td><td class="num">{pct(r["precision"], 0)}</td><td class="num">{pct(r["recall"], 0)}</td>'
        f'<td class="num">{r["support"]}</td></tr>'
        for r in sorted(result["per_class"], key=lambda r: r["f1"])
    )
    out.append(
        '<table class="bars"><caption>카테고리별 F1, 낮은 순</caption><thead><tr><th>카테고리</th><th></th>'
        '<th class="num">F1</th><th class="num">정밀도</th><th class="num">재현율</th><th class="num">골드 장수</th></tr></thead>'
        f"<tbody>{per_class}</tbody></table>"
    )
    return "".join(out)


def standalone(title: str, sections: list[tuple[str, str]]) -> str:
    css = (PACKAGE_DIR / "web" / "static" / "studio.css").read_text(encoding="utf-8")
    body = "".join(f"<section><h2>{escape(name)}</h2>{html}</section>" for name, html in sections)
    return (
        f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"<title>{escape(title)}</title><style>{css}</style></head><body class='report'><main><h1>{escape(title)}</h1>{body}"
        "</main></body></html>"
    )
