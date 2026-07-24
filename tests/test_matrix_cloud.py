import pandas as pd
from autofork.core.matrix import MATRIX_COLUMNS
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
