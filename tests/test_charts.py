

def test_class_donut_folds_small_classes_into_other() -> None:
    import pandas as pd
    from searchingtih.report import charts
    from searchingtih.report.theme import DARK
    boxes = pd.DataFrame({"train": [1000, 500, 300, 5, 4, 3, 2, 1, 1, 1], "valid": [100, 50, 0, 0, 0, 0, 0, 0, 0, 0]})
    fig = charts.class_donut(boxes, [f"c{i}" for i in range(10)], ["train", "valid"], lambda k, **p: k, DARK)
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == ["c0", "c1", "c2", "report.other (7)"]
    empty = charts.class_donut(boxes.assign(valid=0), ["a"] * 10, ["train", "valid"], lambda k, **p: k)
    assert len(empty.axes) == 2
