"""Точка входа: python main.py"""
import sys

from PyQt6.QtWidgets import QApplication

from facerec.ui.model_dialog import ensure_models_gui


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    if not ensure_models_gui():
        return 1
    from facerec.ui.main_window import MainWindow  # после проверки моделей
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
