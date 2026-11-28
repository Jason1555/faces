"""Модуль управления базой лиц: профили, загрузка изображений, просмотр образцов."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QEventLoop, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                             QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                             QPlainTextEdit, QProgressDialog, QPushButton, QSplitter,
                             QVBoxLayout, QWidget)

from .. import config
from ..database import FaceDatabase, Person
from ..enrollment import EnrollmentService, EnrollResult
from ..validation import ValidationError, validate_name
from .camera_hub import CameraHub
from .capture_dialog import CaptureDialog
from .workers import EnrollWorker

_IMAGE_FILTER = "Изображения (" + " ".join(f"*{e}" for e in sorted(config.IMAGE_EXTENSIONS)) + ")"


class DatabaseTab(QWidget):
    database_changed = pyqtSignal()

    def __init__(self, db: FaceDatabase, service: EnrollmentService, hub: CameraHub, parent=None):
        super().__init__(parent)
        self.db, self.service, self.hub = db, service, hub
        self._persons: list[Person] = []
        self._worker: EnrollWorker | None = None
        self._build_ui()
        self.refresh_persons()
        self.hub.scanned.connect(lambda _c: self._update_buttons())
        self.hub.scan_started.connect(self._update_buttons)

    # ---------- интерфейс ----------
    def _build_ui(self) -> None:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск профиля…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        self.person_list = QListWidget()
        self.person_list.currentItemChanged.connect(lambda *_: self._on_person_changed())

        self.btn_new = QPushButton("＋ Новый профиль…")
        self.btn_import = QPushButton("📁 Импорт из папки…")
        self.btn_new.clicked.connect(self.new_profile)
        self.btn_import.clicked.connect(self.import_folder)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        for w in (self.search, self.person_list, self.btn_new, self.btn_import):
            ll.addWidget(w)

        self.title = QLabel("Выберите профиль")
        self.title.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.info = QLabel("")
        self.info.setStyleSheet("color: gray;")
        self.btn_add = QPushButton("🖼 Добавить фото…")
        self.btn_cam = QPushButton("📷 Снять с камеры…")
        self.btn_rename = QPushButton("Переименовать…")
        self.btn_del_sample = QPushButton("Удалить выбранные фото")
        self.btn_del = QPushButton("Удалить профиль")
        self.btn_add.clicked.connect(self.add_photos)
        self.btn_cam.clicked.connect(self.add_from_camera)
        self.btn_rename.clicked.connect(self.rename_profile)
        self.btn_del_sample.clicked.connect(self.delete_samples)
        self.btn_del.clicked.connect(self.delete_profile)

        self.samples = QListWidget()
        self.samples.setViewMode(QListWidget.ViewMode.IconMode)
        self.samples.setIconSize(QSize(120, 120))
        self.samples.setGridSize(QSize(136, 150))
        self.samples.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.samples.setMovement(QListWidget.Movement.Static)
        self.samples.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.samples.itemSelectionChanged.connect(self._update_buttons)

        buttons = QHBoxLayout()
        for b in (self.btn_add, self.btn_cam, self.btn_del_sample):
            buttons.addWidget(b)
        buttons.addStretch(1)
        for b in (self.btn_rename, self.btn_del):
            buttons.addWidget(b)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.title)
        rl.addWidget(self.info)
        rl.addLayout(buttons)
        rl.addWidget(self.samples, 1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 700])

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(130)
        self.log_view.setPlaceholderText("Журнал операций с базой…")

        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addWidget(self.log_view)

    # ---------- состояние ----------
    def current_person(self) -> Person | None:
        item = self.person_list.currentItem()
        pid = item.data(Qt.ItemDataRole.UserRole) if item else None
        return next((p for p in self._persons if p.id == pid), None)

    def log(self, text: str) -> None:
        self.log_view.appendPlainText(text)

    def refresh_persons(self, select_id: int | None = None) -> None:
        if select_id is None and (cur := self.current_person()):
            select_id = cur.id
        self._persons = self.db.list_persons()
        self.person_list.blockSignals(True)
        self.person_list.clear()
        for p in self._persons:
            item = QListWidgetItem(f"{p.name}  ({p.sample_count})")
            item.setData(Qt.ItemDataRole.UserRole, p.id)
            self.person_list.addItem(item)
            if p.id == select_id:
                self.person_list.setCurrentItem(item)
        self.person_list.blockSignals(False)
        self._apply_filter()
        self._on_person_changed()

    def _apply_filter(self) -> None:
        text = self.search.text().strip().casefold()
        for i in range(self.person_list.count()):
            item = self.person_list.item(i)
            item.setHidden(bool(text) and text not in item.text().casefold())

    def _on_person_changed(self) -> None:
        person = self.current_person()
        self.samples.clear()
        if person is None:
            self.title.setText("Выберите профиль")
            self.info.setText(f"Профилей в базе: {len(self._persons)}")
        else:
            self.title.setText(person.name)
            self.info.setText(f"Создан: {person.created_at} · фото: {person.sample_count}")
            for s in self.db.list_samples(person.id):
                item = QListWidgetItem(f"#{s.id} · {s.det_score:.2f}")
                item.setData(Qt.ItemDataRole.UserRole, s.id)
                if s.photo_path and s.photo_path.exists():
                    item.setIcon(QIcon(QPixmap(str(s.photo_path))))
                item.setToolTip(f"Источник: {s.source}\nДобавлено: {s.created_at}")
                self.samples.addItem(item)
        self._update_buttons()

    def _update_buttons(self) -> None:
        has = self.current_person() is not None
        busy = self._worker is not None
        for b in (self.btn_add, self.btn_rename, self.btn_del):
            b.setEnabled(has and not busy)
        self.btn_cam.setEnabled(has and not busy and bool(self.hub.cameras))
        self.btn_cam.setToolTip("" if self.hub.cameras else
                                ("Идёт поиск камер…" if self.hub.scanning
                                 else "Веб-камера не найдена"))
        self.btn_del_sample.setEnabled(has and not busy and bool(self.samples.selectedItems()))
        self.btn_new.setEnabled(not busy)
        self.btn_import.setEnabled(not busy)

    def _changed(self, select_id: int | None = None) -> None:
        self.refresh_persons(select_id)
        self.database_changed.emit()

    # ---------- действия ----------
    def _ask_name(self, title: str, initial: str = "") -> str | None:
        while True:
            text, ok = QInputDialog.getText(self, title, "Имя (ФИО):", text=initial)
            if not ok:
                return None
            try:
                return validate_name(text)
            except ValidationError as e:
                QMessageBox.warning(self, "Некорректное имя", str(e))
                initial = text

    def new_profile(self) -> None:
        while True:
            name = self._ask_name("Новый профиль")
            if name is None:
                return
            try:
                person = self.db.create_person(name)
                break
            except ValueError as e:
                QMessageBox.warning(self, "Профиль не создан", str(e))
        self.log(f"✔ Создан профиль «{person.name}»")
        self._changed(person.id)
        self.add_photos()

    def add_photos(self) -> None:
        person = self.current_person()
        if person is None:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, f"Фотографии для «{person.name}»", "", _IMAGE_FILTER)
        self._run_enroll([(person.name, Path(f)) for f in files], select_id=person.id)

    def add_from_camera(self) -> None:
        person = self.current_person()
        if person is None or not self.hub.cameras:
            return
        dlg = CaptureDialog(self.service, person, self.hub.cameras[0], self)
        dlg.exec()
        if dlg.added:
            self.log(f"✔ «{person.name}»: добавлено снимков с камеры — {dlg.added}")
            self._changed(person.id)

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Папка с подпапками-людьми (Имя_человека/фото.jpg)")
        if not folder:
            return
        tasks = []
        for sub in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
            for f in sorted(sub.iterdir()):
                if f.is_file() and f.suffix.lower() in config.IMAGE_EXTENSIONS:
                    tasks.append((sub.name, f))
        if not tasks:
            QMessageBox.information(
                self, "Нечего импортировать",
                "Изображения не найдены. Ожидаемая структура:\n\n"
                "выбранная_папка/\n    Иван Петров/ 1.jpg, 2.jpg\n    Анна Смирнова/ 1.jpg")
            return
        people = len({n for n, _ in tasks})
        if QMessageBox.question(self, "Импорт", f"Найдено изображений: {len(tasks)}, "
                                f"профилей: {people}. Импортировать?") \
                == QMessageBox.StandardButton.Yes:
            self._run_enroll(tasks)

    def rename_profile(self) -> None:
        person = self.current_person()
        if person is None:
            return
        while True:
            name = self._ask_name("Переименовать профиль", person.name)
            if name is None or name == person.name:
                return
            try:
                self.db.rename_person(person.id, name)
                break
            except ValueError as e:
                QMessageBox.warning(self, "Не удалось переименовать", str(e))
        self.log(f"✔ «{person.name}» переименован в «{name}»")
        self._changed(person.id)

    def delete_profile(self) -> None:
        person = self.current_person()
        if person is None:
            return
        if QMessageBox.question(
                self, "Удаление профиля",
                f"Удалить профиль «{person.name}» и все его фото ({person.sample_count})?\n"
                "Это действие необратимо.") != QMessageBox.StandardButton.Yes:
            return
        self.db.delete_person(person.id)
        self.log(f"✔ Профиль «{person.name}» удалён")
        self._changed()

    def delete_samples(self) -> None:
        person = self.current_person()
        items = self.samples.selectedItems()
        if person is None or not items:
            return
        if QMessageBox.question(self, "Удаление фото", f"Удалить выбранные фото: {len(items)}?") \
                != QMessageBox.StandardButton.Yes:
            return
        for item in items:
            self.db.delete_sample(item.data(Qt.ItemDataRole.UserRole))
        self.log(f"✔ «{person.name}»: удалено фото — {len(items)}")
        self._changed(person.id)

    # ---------- пакетная загрузка ----------
    def _run_enroll(self, tasks: list[tuple[str, Path]], select_id: int | None = None) -> None:
        if not tasks:
            return
        dlg = QProgressDialog("Обработка изображений…", "Отмена", 0, len(tasks), self)
        dlg.setWindowTitle("Загрузка в базу")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)

        worker = EnrollWorker(self.service, tasks, self)
        self._worker = worker
        self._update_buttons()
        stats = {"ok": 0, "fail": 0}

        def on_result(res: EnrollResult) -> None:
            if res.ok:
                stats["ok"] += 1
                extra = f" ⚠ {'; '.join(res.warnings)}" if res.warnings else ""
                self.log(f"✔ {res.person_name} ← {res.source}{extra}")
            else:
                stats["fail"] += 1
                self.log(f"✖ {res.person_name} ← {res.source}: {res.message}")

        def on_progress(done: int, total: int, name: str) -> None:
            dlg.setValue(done)
            dlg.setLabelText(f"Обработано {done} из {total}: {name}")

        worker.result.connect(on_result)
        worker.progress.connect(on_progress)
        dlg.canceled.connect(worker.requestInterruption)
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        worker.start()
        loop.exec()
        worker.wait()
        dlg.close()
        self._worker = None

        self.log(f"Итого: добавлено {stats['ok']}, отклонено {stats['fail']}")
        last = tasks[-1][0]
        person = self.db.find_person(last)
        self._changed(select_id or (person.id if person else None))
        if stats["fail"]:
            QMessageBox.information(
                self, "Загрузка завершена",
                f"Добавлено: {stats['ok']}\nОтклонено: {stats['fail']}\n\n"
                "Причины отказа записаны в журнал внизу окна.")
