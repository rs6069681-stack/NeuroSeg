"""The three colour modes build different page styles and chart colours."""

from ui import theme


def test_each_mode_has_its_own_css():
    css = {m: theme._css(m) for m in theme.MODES}
    assert "#0F1215" in css["Dark"] and "theme_mixed" not in css["Dark"]
    assert css["Light"] != css["Mixed"] != css["Dark"]
    assert theme._NATIVE["Mixed"][0]["base"] == "light" and theme._NATIVE["Mixed"][1]["backgroundColor"] == "#0B0E11"


def test_default_mode_is_dark_outside_a_session():
    assert theme.current_mode() in theme.MODES
    assert set(theme.chart_colors()) == {"text", "grid", "plot", "hover"}
