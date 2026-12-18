from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_replay_controls_and_sparse_coverage_warning_are_present():
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")

    assert 'id="issue-range"' in html
    assert 'id="issue-position"' in html
    assert 'id="issue-coverage"' in html
    assert 'id="coverage-warning"' in html
    assert "chooseMedianCoverageIndex" in js
    assert "selectFromCoveragePlot" in js
    assert "VERY SPARSE SPATIAL SUPPORT" in js
    assert ".range-control" in css
    assert ".coverage-warning" in css
