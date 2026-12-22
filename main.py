import os
import sys

from src.database import init_db
from src.ui.main_window import MainWindow

if __name__ == "__main__":
    init_db()
    app = MainWindow()
    app.mainloop()