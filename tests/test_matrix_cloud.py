import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
from autofork.core.recommend import Recommendation
from autofork.ui.widgets.matrix_cloud_3d import MatrixCloud3D


def _matrix(n=6):
    rows = []
    for i in range(n):
        rows.append([i, 30 + i * 10, i * 20, *[float(i + k) for k in range(10)]])
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS)


def test_channel_combo_has_ten_gauges(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    assert w.channel_combo.count() == 10
    assert w.channel_combo.itemData(0) == "SG1"
    assert w.channel_combo.itemData(9) == "SG10"


def test_set_matrix_renders_scatter(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    df = _matrix(6)
    w.set_matrix(df)
    # one scatter collection with one point per matrix row
    assert len(w.ax.collections) == 1
    assert w.ax.collections[0]._offsets3d[0].shape[0] == 6


def test_hidden_widget_does_not_render(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    # not shown → isVisible() is False → no scatter built
    w.set_matrix(_matrix(6))
    assert len(w.ax.collections) == 0


def test_channel_change_updates_z(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_matrix(_matrix(6))
    z_first = w.ax.collections[0]._offsets3d[2].copy()
    w.channel_combo.setCurrentIndex(9)  # SG10
    z_last = w.ax.collections[0]._offsets3d[2]
    assert len(w.ax.collections) == 1        # still a single scatter
    assert not (z_first == z_last).all()     # Z data actually changed


def test_recommendation_adds_highlight_and_dropline(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_matrix(_matrix(6))
    rec = Recommendation(angle=70.0, load=40.0, raw_angle=71.0, raw_load=39.0, in_envelope=True)
    target = [float(k) for k in range(10)]  # SG1..SG10 = 0..9
    w.set_recommendation(rec, target)
    # base scatter + highlight scatter = 2 collections; drop line = 1 line
    assert len(w.ax.collections) == 2
    assert len(w.ax.lines) == 1


def test_recommendation_survives_channel_change(qtbot):
    w = MatrixCloud3D()
    qtbot.addWidget(w)
    w.setVisible(True)
    w.set_matrix(_matrix(6))
    rec = Recommendation(angle=70.0, load=40.0, raw_angle=70.0, raw_load=40.0, in_envelope=True)
    w.set_recommendation(rec, [float(k) for k in range(10)])
    w.channel_combo.setCurrentIndex(4)  # SG5
    assert len(w.ax.collections) == 2  # highlight re-drawn after re-render
    assert len(w.ax.lines) == 1
