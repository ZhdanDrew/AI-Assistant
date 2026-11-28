import argparse
import logging
import os
import sys
import tempfile
from logging.handlers import RotatingFileHandler
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        metavar="RESULT",
        help="exercise both windows with a local question and exit",
    )
    parser.add_argument(
        "--audio", type=Path, help="replay a 16-bit PCM WAV during the smoke test"
    )
    args = parser.parse_args()
    scratch = None
    if args.smoke_test and not os.environ.get("INSTANT_INTERVIEW_HOME"):
        scratch = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        os.environ["INSTANT_INTERVIEW_HOME"] = scratch.name
    from app.config import home

    handler = RotatingFileHandler(
        home() / "diagnostics.log", maxBytes=250000, backupCount=2, encoding="utf-8"
    )
    logging.basicConfig(
        handlers=[handler],
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from app.ui import Window

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Instant Interview AI")
    if args.smoke_test:
        from app.config import Settings

        window = Window(Settings(cloud_audio=False, cloud_text=False, retention=0))
        window.s.cloud_audio = window.s.cloud_text = False
        window.s.retention = 0
    else:
        window = Window()
    window.show()
    if args.smoke_test:
        import json

        window.overlay.show()
        if args.audio:
            window.engine.request(window.engine.listen(args.audio))
        else:
            window.engine.call(window.engine.submit, "What is a lifeboat?")

        def check():
            if window.answer and window.last_latency is not None:
                Path(args.smoke_test).write_text(
                    json.dumps(
                        {
                            "answer": window.answer,
                            "source": window.source,
                            "question": window.question,
                            "device": getattr(window.engine.local, "device", None),
                            "paint_ms": window.last_latency,
                        }
                    ),
                    encoding="utf-8",
                )
                window.close()
                app.quit()

        timer = QTimer()
        timer.timeout.connect(check)
        timer.start(40)
        QTimer.singleShot(
            45000,
            lambda: (
                (window.close(), app.exit(2))
                if not Path(args.smoke_test).exists()
                else None
            ),
        )
    result = app.exec()
    if scratch:
        os.environ.pop("INSTANT_INTERVIEW_HOME", None)
        scratch.cleanup()
    return result


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
