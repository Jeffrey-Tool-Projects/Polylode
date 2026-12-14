import pytest


def test_save_original_glb_after_preparing_display_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from polylode.extractor import preview
    app = QApplication.instance() or QApplication([])
    panel = preview.PreviewPanel()
    assert not panel.save_glb.isEnabled()
    source = preview.triangle_glb(tmp_path / "original.glb")
    display = tmp_path / "display.glb"
    display.write_bytes(b"display")
    monkeypatch.setattr(panel, "_ensure_host", lambda: None)
    monkeypatch.setattr(preview, "shown_copy", lambda path: display)
    monkeypatch.setattr(preview, "model_bounds", lambda path: None)
    callbacks = []
    monkeypatch.setattr(preview, "background", lambda owner, work, done: callbacks.append((work, done)))
    panel.show_file(source, "test")
    assert not panel.save_glb.isEnabled()
    work, done = callbacks.pop()
    done(work(), None)
    assert panel.save_glb.isEnabled()
    target = tmp_path / "模型.glb"
    monkeypatch.setattr(panel, "_glb_destination", lambda path: target)
    panel.save_glb.click()
    assert not panel.save_glb.isEnabled()
    panel.show_message("clear")
    work, done = callbacks.pop()
    done(work(), None)
    assert target.read_bytes() == source.read_bytes()
    assert not panel.save_glb.isEnabled()
    assert panel.caption.text() == "clear"
    panel.deleteLater()
    app.processEvents()


def test_truncated_glb_preserves_existing_file(tmp_path):
    from polylode.extractor import preview
    source = preview.triangle_glb(tmp_path / "source.glb")
    target = tmp_path / "existing.glb"
    target.write_bytes(b"old")
    source.write_bytes(source.read_bytes()[:-1])
    with pytest.raises(ValueError):
        preview.save_glb_copy(source, target)
    assert target.read_bytes() == b"old"
