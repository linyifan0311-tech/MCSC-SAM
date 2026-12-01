# -*- coding: utf-8 -*-
# Place alongside the original step*.py scripts and run in the original Python environment.
import sys
import os
import glob
import subprocess
import pandas as pd
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QFileDialog, QTextBrowser, QGroupBox, QMessageBox,
    QScrollArea, QGridLayout, QTabWidget, QSplitter,
    QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont, QPixmap

# ================= Global default configurations (fixed, not shown in UI) =================
ENV_MAIN = sys.executable  # main environment (Python 3.13)
ENV_GEO = r"C:\Users\Lenovo\.conda\envs\airmeasurer\python.exe"  # point cloud environment (Python 3.8)

DEFAULT_YOLO_WEIGHT = r"I:\experiment\ultralytics-yolo11-main\runs\train-shumu\exp3\weights\best.pt"
DEFAULT_SAM1_ORIGINAL = r"F:\citrus\code\weights\sam_vit_b_01ec64.pth"
#r"I:\experiment\segment-anything-main\sam_vit_b_01ec64.pth"
DEFAULT_SAM1_FINETUNED = r"I:\baisha\2025.10.27\train\data_multipoint\result_multipoint _1\best_sam_decoder.pth"


# ================= 1. Asynchronous worker thread with interrupt mechanism =================
class WorkerThread(QThread):
    finished_signal = pyqtSignal(str, str)
    error_signal = pyqtSignal(str)
    log_signal = pyqtSignal(str)

    def __init__(self, task_type, python_exe, cmd_script):
        super().__init__()
        self.task_type = task_type
        self.python_exe = python_exe
        self.cmd_script = cmd_script
        self.process = None
        self.is_killed = False

    def run(self):
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            self.process = subprocess.Popen(
                [self.python_exe, "-c", self.cmd_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace',
                env=env,
                cwd=os.path.dirname(os.path.abspath(__file__))
            )

            try:
                for line in iter(self.process.stdout.readline, ''):
                    if line:
                        self.log_signal.emit(line.strip())
            except Exception:
                pass

            self.process.stdout.close()
            return_code = self.process.wait()

            if self.is_killed:
                self.error_signal.emit("🚫 Task forcibly interrupted by user!")
            elif return_code == 0:
                self.finished_signal.emit(self.task_type, f"[{self.task_type.upper()}] Task completed successfully!")
            else:
                self.error_signal.emit(f"Execution failed, subprocess returned code: {return_code}. Check logs.")
        except Exception as e:
            if not self.is_killed:
                self.error_signal.emit(f"Exception while launching process: {str(e)}")

    def stop(self):
        """Force‑kill the process tree"""
        self.is_killed = True
        if self.process:
            try:
                if os.name == 'nt':
                    subprocess.call(['taskkill', '/F', '/T', '/PID', str(self.process.pid)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    self.process.kill()
            except Exception as e:
                print(f"Error terminating process tree: {e}")


# ================= 2. Base main window (original qt.py) =================
class MCSCMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Citrus Crop Phenotypic Trait Intelligent Analysis System")
        self.resize(1600, 900)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(self.main_splitter)

        self.init_left_panel()
        self.init_right_panel()

        self.apply_styles()
        self.setup_sync_and_validation()

    def init_left_panel(self):
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(10, 10, 10, 10)

        self.main_tabs = QTabWidget()
        self.main_tabs.setObjectName("mainTabs")

        # Set an explicit bold font so Qt calculates the correct width.
        tab_font = QFont("Microsoft YaHei", 10, QFont.Bold)
        self.main_tabs.setFont(tab_font)

        # Size tabs to their contents and enable scrolling.
        self.main_tabs.tabBar().setExpanding(False)
        self.main_tabs.tabBar().setUsesScrollButtons(True)

        self.seg_class_widget = QWidget()
        seg_class_layout = QVBoxLayout(self.seg_class_widget)
        seg_class_layout.setContentsMargins(5, 10, 5, 5)

        self.seg_tabs = QTabWidget()
        self.seg_tabs.setObjectName("subTabs")

        self.init_sub_tab1()
        self.init_sub_tab2()
        self.init_sub_tab3()

        seg_class_layout.addWidget(self.seg_tabs)
        self.main_tabs.addTab(self.seg_class_widget, "MCSC-SAM Segmentation")

        left_layout.addWidget(self.main_tabs)

        # ----------------- Log & Console -----------------
        log_group = QGroupBox("🖥️ Log & Console")
        log_layout = QVBoxLayout()

        self.btn_stop = QPushButton("⏹ Force Stop Current Task")
        self.btn_stop.setObjectName("stop_btn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_current_task)
        log_layout.addWidget(self.btn_stop)

        self.log_browser = QTextBrowser()
        self.log_browser.setFont(QFont("Consolas", 10))
        log_layout.addWidget(self.log_browser)
        log_group.setLayout(log_layout)

        left_layout.addWidget(log_group)
        left_layout.setStretch(0, 3)
        left_layout.setStretch(1, 2)
        self.main_splitter.addWidget(left_widget)

    def init_right_panel(self):
        self.right_group = QGroupBox("🖼️ Visualization Center")
        right_layout = QVBoxLayout()

        self.img_scroll = QScrollArea()
        self.img_scroll.setWidgetResizable(True)
        self.img_scroll.setStyleSheet("background-color: #232429; border-radius: 6px;")

        self.set_empty_visualization("No preview image\n\nImport an image or run steps, results will appear here.")

        right_layout.addWidget(self.img_scroll)
        self.right_group.setLayout(right_layout)
        self.main_splitter.addWidget(self.right_group)
        self.main_splitter.setSizes([600, 750])

    def create_input_row(self, layout, row, label_text, placeholder, is_dir=False, default_val=""):
        lbl = QLabel(label_text)
        lbl.setFixedWidth(160)
        line_edit = QLineEdit()
        line_edit.setPlaceholderText(placeholder)
        if default_val:
            line_edit.setText(default_val)
        btn = QPushButton("Browse")
        btn.setFixedWidth(75)
        btn.setObjectName("browse_btn")

        def browse():
            if is_dir:
                path = QFileDialog.getExistingDirectory(self, f"Select {label_text.strip(':')}")
            else:
                path, _ = QFileDialog.getOpenFileName(self, f"Select {label_text.strip(':')}")
            if path:
                line_edit.setText(path.replace('\\', '/'))

        btn.clicked.connect(browse)

        layout.addWidget(lbl, row, 0)
        layout.addWidget(line_edit, row, 1)
        layout.addWidget(btn, row, 2)
        return line_edit

    # ================= Sub‑tab construction =================
    def init_sub_tab1(self):
        tab = QWidget()
        layout = QGridLayout(tab)
        self.s1_png = self.create_input_row(layout, 0, "Orthomosaic (PNG):", "Select orthomosaic(PNG)...")
        self.s1_yolo = self.create_input_row(layout, 1, "YOLO Weight (.pt):", "Select YOLO training weight...",
                                             default_val=None)
        self.s1_out = self.create_input_row(layout, 2, "YOLO Masks Directory:", "Path for YOLO masks...", is_dir=True)

        self.s1_png.textChanged.connect(lambda: self.load_and_render_single_image(self.s1_png.text()))

        self.btn_s1 = QPushButton("▶ Run 1.1 (YOLO Initial Detection)")
        self.btn_s1.setEnabled(False)
        self.btn_s1.clicked.connect(self.run_step1)
        layout.addWidget(self.btn_s1, 3, 0, 1, 3)
        self.seg_tabs.addTab(tab, "  1.1 YOLO Initial Detection  ")

    def init_sub_tab2(self):
        tab = QWidget()
        layout = QGridLayout(tab)
        self.s2_mask = self.create_input_row(layout, 0, "YOLO Mask:", "Select masks directory from 1.1...", is_dir=True)
        self.s2_tif = self.create_input_row(layout, 1, "Original Orthomosaic (TIF):", "Select orthomosaic(.tif)...")
        self.s2_las = self.create_input_row(layout, 2, "Original Point Cloud (LAS):", "Select complete point cloud(.las)...")
        self.s2_out = self.create_input_row(layout, 3, "Point Cloud Cluster Directory:", "Path for individual point cloud cluster...", is_dir=True)

        self.btn_s2 = QPushButton("▶ Run 1.2 (Point Cloud Clipping)")
        self.btn_s2.setEnabled(False)
        self.btn_s2.clicked.connect(self.run_step2)
        layout.addWidget(self.btn_s2, 4, 0, 1, 3)
        self.seg_tabs.addTab(tab, "  1.2 Point Cloud Clipping  ")

    def init_sub_tab3(self):
        tab = QWidget()
        layout = QGridLayout(tab)
        self.s3_png = self.create_input_row(layout, 0, "Orthomosaic (PNG):", "Select orthomosaic(PNG)...")
        self.s3_tif = self.create_input_row(layout, 1, "Original Orthomosaic (TIF):", "Select orthomosaic(.tif)...")
        self.s3_las_dir = self.create_input_row(layout, 2, "Point Cloud Cluster:", "Select point cloud cluster from 1.2...", is_dir=True)

        self.s3_yolo = self.create_input_row(layout, 3, "YOLO Weight (.pt):", "Select YOLO training weight......",
                                             default_val=None)
        self.s3_sam1_ft = self.create_input_row(layout, 4, "Fine‑tuned SAM1 Weight:", "Select fine‑tuned SAM1 training weight...",
                                                default_val=None)
        self.s3_out = self.create_input_row(layout, 5, "MCSC-SAM Mask Directory:", "Path for MCSC-SAM mask...", is_dir=True)

        self.btn_s3 = QPushButton("▶ Run 1.3 (MCSC-SAM Segmentation)")
        self.btn_s3.setEnabled(False)
        self.btn_s3.clicked.connect(self.run_step3)
        layout.addWidget(self.btn_s3, 6, 0, 1, 3)
        self.seg_tabs.addTab(tab, "  1.3 MCSC‑SAM Segmentation  ")

    # ================= Sync & validation =================
    def setup_sync_and_validation(self):
        def sync_text(source, target):
            if target.text() != source.text(): target.setText(source.text())

        self.s1_png.textChanged.connect(lambda: sync_text(self.s1_png, self.s3_png))
        self.s3_png.textChanged.connect(lambda: sync_text(self.s3_png, self.s1_png))
        self.s1_yolo.textChanged.connect(lambda: sync_text(self.s1_yolo, self.s3_yolo))
        self.s3_yolo.textChanged.connect(lambda: sync_text(self.s3_yolo, self.s1_yolo))
        self.s2_tif.textChanged.connect(lambda: sync_text(self.s2_tif, self.s3_tif))
        self.s3_tif.textChanged.connect(lambda: sync_text(self.s3_tif, self.s2_tif))

        for inp in [self.s1_png, self.s1_yolo, self.s1_out,
                    self.s2_mask, self.s2_tif, self.s2_las, self.s2_out,
                    self.s3_png, self.s3_tif, self.s3_las_dir, self.s3_yolo, self.s3_sam1_ft, self.s3_out]:
            inp.textChanged.connect(self.check_button_states)

        sync_text(self.s1_yolo, self.s3_yolo)
        self.check_button_states()

    def check_button_states(self):
        self.btn_s1.setEnabled(all(bool(t.text().strip()) for t in [self.s1_png, self.s1_yolo, self.s1_out]))
        self.btn_s2.setEnabled(
            all(bool(t.text().strip()) for t in [self.s2_mask, self.s2_tif, self.s2_las, self.s2_out]))
        self.btn_s3.setEnabled(all(bool(t.text().strip()) for t in
                                   [self.s3_png, self.s3_tif, self.s3_las_dir, self.s3_yolo, self.s3_sam1_ft,
                                    self.s3_out]))

    # ================= Visualization rendering =================
    def set_empty_visualization(self, text):
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #7f8c8d; font-size: 14px; font-weight: bold;")
        self.img_scroll.setWidget(lbl)

    def load_and_render_single_image(self, img_path, title=None):
        if not os.path.exists(img_path): return
        pixmap = QPixmap(img_path)
        if pixmap.isNull(): return

        container = QWidget()
        layout = QVBoxLayout(container)

        if title:
            title_lbl = QLabel(title)
            title_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #E6A23C; padding: 10px;")
            title_lbl.setAlignment(Qt.AlignCenter)
            layout.addWidget(title_lbl)

        lbl = QLabel()
        # 获取视口可视区域的宽高，并扣除边距和标题占据的空间
        vw = self.img_scroll.viewport().width() - 20
        vh = self.img_scroll.viewport().height() - (60 if title else 20)

        # 使用 Qt.KeepAspectRatio 限制宽高双向，保证图片完全可见
        if vw > 0 and vh > 0:
            scaled = pixmap.scaled(vw, vh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        else:
            scaled = pixmap.scaledToWidth(800, Qt.SmoothTransformation)

        lbl.setPixmap(scaled)
        lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(lbl)
        self.img_scroll.setWidget(container)

    def load_and_render_grid(self, arg1, arg2=None, max_display=9):
        # 自动兼容两种调用方式：
        # 1. 带标题调用: self.load_and_render_grid("标题", img_paths)
        # 2. 无标题调用: self.load_and_render_grid(img_paths)
        if isinstance(arg1, str):
            title = arg1
            img_paths = arg2
        else:
            title = None
            img_paths = arg1

        if not img_paths: return

        container = QWidget()
        layout = QGridLayout(container)

        start_row = 0
        # 只有在存在标题时，才创建标题 UI 并占用第 0 行
        if title:
            title_lbl = QLabel(title)
            title_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #E6A23C; padding: 10px;")
            title_lbl.setAlignment(Qt.AlignCenter)
            layout.addWidget(title_lbl, 0, 0, 1, 3)
            start_row = 1

        paths_to_show = img_paths[:max_display]
        row, col = start_row, 0
        for path in paths_to_show:
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                lbl = QLabel()
                scaled = pixmap.scaled(180, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                lbl.setPixmap(scaled)
                lbl.setAlignment(Qt.AlignCenter)
                layout.addWidget(lbl, row, col)
                col += 1
                if col >= 3:
                    col = 0
                    row += 1

        self.img_scroll.setWidget(container)

    def load_and_render_side_by_side(self, title, img_path1, arg3=None, arg4=None, arg5=None):
        # 兼容两种调用方式：
        # 1. 有 Label 调用: self.load_and_render_side_by_side("标题", path1, "标签1", path2, "标签2")
        # 2. 无 Label 调用: self.load_and_render_side_by_side("标题", path1, path2)
        if arg5 is not None:
            label1 = arg3
            img_path2 = arg4
            label2 = arg5
        else:
            label1 = None
            img_path2 = arg3
            label2 = None

        container = QWidget()
        layout = QGridLayout(container)
        layout.setVerticalSpacing(5)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #67C23A; padding: 5px;")
        title_lbl.setAlignment(Qt.AlignCenter)
        title_lbl.setMaximumHeight(40)
        layout.addWidget(title_lbl, 0, 0, 1, 2)

        # 宽度平分。如果无标签，上下留白可以适当减少（从 100 缩减至 60），将更多高度空间让给图片
        vw = (self.img_scroll.viewport().width() // 2) - 20
        vh_margin = 100 if (label1 or label2) else 60
        vh = self.img_scroll.viewport().height() - vh_margin

        for idx, (path, text) in enumerate([(img_path1, label1), (img_path2, label2)]):
            if path and os.path.exists(path):
                pixmap = QPixmap(path)
                lbl_img = QLabel()

                if vw > 0 and vh > 0:
                    scaled = pixmap.scaled(vw, vh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                else:
                    scaled = pixmap.scaledToWidth(400, Qt.SmoothTransformation)

                lbl_img.setPixmap(scaled)
                lbl_img.setAlignment(Qt.AlignTop | Qt.AlignHCenter)

                # 只有当传入了标签文本时，才创建文本控件占用 UI 空间
                if text:
                    lbl_txt = QLabel(text)
                    lbl_txt.setAlignment(Qt.AlignCenter)
                    lbl_txt.setStyleSheet("color: #334155; font-weight: bold; padding: 5px;")
                    lbl_txt.setMaximumHeight(30)
                    layout.addWidget(lbl_txt, 1, idx)

                layout.addWidget(lbl_img, 2, idx)

        layout.setRowStretch(0, 0)
        layout.setRowStretch(1, 0)
        layout.setRowStretch(2, 1)

        self.img_scroll.setWidget(container)

    # ================= Task scheduling & interruption =================
    def append_log(self, text):
        self.log_browser.append(text)
        self.log_browser.moveCursor(self.log_browser.textCursor().End)

    def stop_current_task(self):
        if hasattr(self, 'worker') and self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, 'Confirm Force Stop',
                'Warning: Forcing stop may corrupt or incomplete files being generated.\n\nAre you sure you want to stop immediately?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.btn_stop.setEnabled(False)
                self.btn_stop.setText("Killing process tree...")
                self.append_log("\n⚠️ [Interrupt] User requested stop, killing process tree via Windows...\n")
                self.worker.stop()

    def start_task(self, task_type, python_exe, cmd_script, btn):
        btn.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_stop.setText("⏹ Force Stop Current Task")
        btn.setText("⏳ Processing...")
        self.append_log(f"\n[{'=' * 40}]\n🚀 Starting computation engine: {python_exe}\n")

        self.worker = WorkerThread(task_type, python_exe, cmd_script)
        self.worker.log_signal.connect(self.append_log)
        self.worker.finished_signal.connect(lambda t, msg: self.on_task_finished(t, msg, btn))
        self.worker.error_signal.connect(lambda msg: self.on_task_error(msg, btn))
        self.worker.start()

    def on_task_finished(self, task_type, msg, btn):
        btn.setText("▶ Re-run")
        self.btn_stop.setEnabled(False)

        if task_type == "step1":
            mask_dir = os.path.join(self.s1_out.text(), "masks").replace('\\', '/')
            self.s2_mask.setText(mask_dir)
            self.append_log(f"🔄 Mask directory auto‑filled into 1.2 -> {mask_dir}")
            self.seg_tabs.setCurrentIndex(1)

            yolo_preview = os.path.join(self.s1_out.text(), "yolo_preview.png")
            if os.path.exists(yolo_preview):
                self.load_and_render_single_image(yolo_preview)
            else:
                self.append_log("⚠️ yolo_preview.png not found for global box display.")

        elif task_type == "step2":
            las_dir = os.path.join(self.s2_out.text(), "cropped_pointclouds").replace('\\', '/')
            self.s3_las_dir.setText(las_dir)
            self.append_log(f"🔄 Point cloud directory auto‑filled into 1.3 -> {las_dir}")
            self.seg_tabs.setCurrentIndex(2)

            las_previews = glob.glob(os.path.join(las_dir, "las_preview_*.png"))
            if las_previews:
                self.load_and_render_grid(las_previews)

        elif task_type == "step3":
            orig_png = self.s3_png.text()
            final_mask = os.path.join(self.s3_out.text(), "final_merged_mask.png")
            if os.path.exists(orig_png) and os.path.exists(final_mask):
                self.load_and_render_side_by_side("🎉 1.3: MCSC-SAM final global mask",
                                                  orig_png, "Original Orthomosaic (PNG)",
                                                  final_mask, "Final MCSC merged mask (PNG)")

        self.check_button_states()
        QMessageBox.information(self, "Execution Successful", msg)

    def on_task_error(self, msg, btn):
        btn.setText("▶ Run terminated or error, click to retry")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setText("⏹ Force Stop Current Task")
        self.check_button_states()
        if "Task forcibly interrupted" in msg:
            QMessageBox.warning(self, "Interrupted", msg)
        else:
            QMessageBox.critical(self, "Execution Failed", msg)

    # ================= Algorithm script injection =================
    def run_step1(self):
        cmd = f"""
import step1_yolo_mask
step1_yolo_mask.run_tiled_inference_with_masks(r"{self.s1_png.text()}", r"{self.s1_yolo.text()}", r"{self.s1_out.text()}")
"""
        self.start_task("step1", ENV_MAIN, cmd, self.btn_s1)

    def run_step2(self):
        cmd = f"""
import os, glob
import step2_divide_pointcloud
out_img = os.path.join(r"{self.s2_out.text()}", "segmented_results")
out_las = os.path.join(r"{self.s2_out.text()}", "cropped_pointclouds")
step2_divide_pointcloud.batch_process(r"{self.s2_mask.text()}", r"{self.s2_tif.text()}", r"{self.s2_las.text()}", out_img, out_las)

try:
    import laspy
    import matplotlib.pyplot as plt

    las_files = glob.glob(os.path.join(out_las, "*.las"))
    max_preview = min(9, len(las_files))

    for i in range(max_preview):
        las = laspy.file.File(las_files[i], mode="r")

        plt.figure(figsize=(4,4))
        skip = max(1, int(len(las.x) / 50000))
        plt.scatter(las.x[::skip], las.y[::skip], c=las.z[::skip], s=1, cmap='viridis')

        plt.axis('equal')
        plt.axis('off')
        plt.savefig(os.path.join(out_las, f"las_preview_{{i}}.png"), bbox_inches='tight')
        plt.close()
        las.close()
except Exception as e:
    print(f"Point cloud preview generation skipped (does not affect core data): {{e}}")
"""
        self.start_task("step2", ENV_GEO, cmd, self.btn_s2)

    def run_step3(self):
        cmd = f"""
import os
import MCSC_SAM_ph
MCSC_SAM_ph.Config.image_path = r"{self.s3_png.text()}"
MCSC_SAM_ph.Config.ortho_path = r"{self.s3_tif.text()}"
MCSC_SAM_ph.Config.las_path = r"{self.s3_las_dir.text()}"
MCSC_SAM_ph.Config.yolo_model_path = r"{self.s3_yolo.text()}"
MCSC_SAM_ph.Config.sam1_checkpoint = r"{DEFAULT_SAM1_ORIGINAL}"
MCSC_SAM_ph.Config.sam1_finetuned_decoder = r"{self.s3_sam1_ft.text()}"
MCSC_SAM_ph.Config.output_dir = r"{self.s3_out.text()}"
MCSC_SAM_ph.Config.individual_mask_dir = os.path.join(r"{self.s3_out.text()}", "individual_masks")
os.makedirs(MCSC_SAM_ph.Config.output_dir, exist_ok=True)
os.makedirs(MCSC_SAM_ph.Config.individual_mask_dir, exist_ok=True)
MCSC_SAM_ph.main()
"""
        self.start_task("step3", ENV_MAIN, cmd, self.btn_s3)

    # ================= Styles =================
    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #F4F6F9; font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif; }

            /* ===== Main tabs ===== */
            QTabWidget#mainTabs::pane { border: 1px solid #DCDFE6; border-radius: 6px; background: #FFFFFF; }
            QTabWidget#mainTabs QTabBar::tab {
                background: #E4E7ED; color: #606266;
                padding: 12px 24px;
                font-weight: bold; font-size: 13px;
                border-top-left-radius: 6px; border-top-right-radius: 6px;
                margin-right: 2px;
            }
            QTabWidget#mainTabs QTabBar::tab:selected { background: #409EFF; color: #FFFFFF; }

            /* ===== Sub-tabs ===== */
            QTabWidget#subTabs::pane { border: 1px solid #E4E7ED; background: #FAFAFA; border-radius: 4px; }
            QTabWidget#subTabs QTabBar::tab {
                background: #F2F6FC; color: #909399;
                padding: 8px 16px;
                font-size: 12px; font-weight: 500;
                border-radius: 0px; margin-right: 1px;
            }
            QTabWidget#subTabs QTabBar::tab:selected {
                background: #FAFAFA; color: #303133;
                border-bottom: 2px solid #409EFF;
                font-weight: bold;   /* Keep bold text with sufficient width. */
            }

            /* ===== Group boxes ===== */
            QGroupBox { background-color: #FFFFFF; border: 1px solid #E4E7ED; border-radius: 8px; margin-top: 15px; font-weight: bold; font-size: 13px; color: #303133; }
            QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 5px; color: #409EFF; }

            /* ===== Labels ===== */
            QLabel { font-size: 12px; color: #606266; font-weight: 500; }

            /* ===== Input fields ===== */
            QLineEdit { border: 1px solid #DCDFE6; border-radius: 4px; padding: 6px; font-size: 12px; background-color: #FFFFFF; color: #303133; }
            QLineEdit:focus { border: 1px solid #409EFF; }

            /* ===== Buttons (allow text wrapping) ===== */
            QPushButton {
                background-color: #409EFF; color: #FFFFFF;
                border: none; border-radius: 4px;
                padding: 10px 15px;
                font-size: 12px; font-weight: bold;
                white-space: normal;      /* Allow text wrapping. */
                text-align: center;
            }
            QPushButton:hover { background-color: #66B1FF; }
            QPushButton:disabled { background-color: #C0C4CC; color: #FFFFFF; }

            QPushButton#browse_btn {
                background-color: #909399;
                white-space: nowrap;      /* Keep browse buttons on one line. */
            }
            QPushButton#browse_btn:hover { background-color: #A6A9AD; }

            QPushButton#stop_btn {
                background-color: #F56C6C;
                margin-bottom: 5px;
                white-space: nowrap;      /* Keep stop buttons on one line. */
            }
            QPushButton#stop_btn:hover { background-color: #F78989; }
            QPushButton#stop_btn:disabled { background-color: #FAB6B6; }

            /* ===== Log panel ===== */
            QTextBrowser { background-color: #1E1E1E; color: #D4D4D4; border: 1px solid #333333; border-radius: 6px; padding: 10px; font-family: Consolas, monospace; }
        """)


# ================= 3. Extended window – Mask Segmentation & Trait Extraction (qt2.py) =================
class AdvancedUAVEngine(MCSCMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Citrus Crop Phenotypic Trait Intelligent Analysis System")

        self.init_tab2_panel()
        self.setup_tab2_sync()

        self.main_tabs.currentChanged.connect(self.on_main_tab_changed)
        self.tab2_sub_tabs.currentChanged.connect(self.on_sub_tab_changed)

    def init_tab2_panel(self):
        self.tab2_widget = QWidget()
        tab2_layout = QVBoxLayout(self.tab2_widget)
        tab2_layout.setContentsMargins(5, 10, 5, 5)

        self.tab2_sub_tabs = QTabWidget()
        self.tab2_sub_tabs.setObjectName("subTabs")

        self.init_t2_sub1()
        self.init_t2_sub2()
        self.init_t2_sub3()

        tab2_layout.addWidget(self.tab2_sub_tabs)
        self.main_tabs.addTab(self.tab2_widget, "Mask Segmentation && Trait Extraction")

    def init_t2_sub1(self):
        tab = QWidget()
        layout = QGridLayout(tab)

        self.t2_s1_mask = self.create_input_row(layout, 0, "MCSC-SAM Mask:",
                                                "Select individual masks directory from 1.3...", is_dir=True)
        self.t2_s1_tif = self.create_input_row(layout, 1, "Original Orthomosaic (TIF):", "Select orthomosaic(.tif)...")
        self.t2_s1_las = self.create_input_row(layout, 2, "Original Point Cloud (LAS):", "Select complete point cloud(.las)...")
        self.t2_s1_out = self.create_input_row(layout, 3, "Mask Segmentation Directory:", "Path for mask segmentation...", is_dir=True)

        self.btn_t2_s1 = QPushButton("▶ Run 2.1 (Individual tree masks segmentation)")
        self.btn_t2_s1.setEnabled(False)
        self.btn_t2_s1.clicked.connect(self.run_t2_s1)
        layout.addWidget(self.btn_t2_s1, 4, 0, 1, 3)
        self.tab2_sub_tabs.addTab(tab, "  2.1 Mask Segmentation  ")

    def init_t2_sub2(self):
        tab = QWidget()
        layout = QGridLayout(tab)

        self.t2_s2_img_dir = self.create_input_row(layout, 0, "Segmented Orthomosaic:",
                                                   "Select orthomosaic segmented results from 2.1...", is_dir=True)
        self.t2_s2_las_dir = self.create_input_row(layout, 1, "Segmented Point Cloud:",
                                                   "Select point cloud segmented results from 2.1...", is_dir=True)
        self.t2_s2_orig_tif = self.create_input_row(layout, 2, "Original Orthomosaic (TIF):", "Select  orthomosaic(.tif)...")
        self.t2_s2_out = self.create_input_row(layout, 3, "Final Results Directory:",
                                               "Path for final orthomosaic and point cloud...", is_dir=True)

        self.btn_t2_s2 = QPushButton("▶ Run 2.2 (Multiple step post-processing)")
        self.btn_t2_s2.setEnabled(False)
        self.btn_t2_s2.clicked.connect(self.run_t2_s2)
        layout.addWidget(self.btn_t2_s2, 4, 0, 1, 3)
        self.tab2_sub_tabs.addTab(tab, "  2.2 Post‑processing  ")

    def init_t2_sub3(self):
        tab = QWidget()
        layout = QGridLayout(tab)

        self.t2_s3_ortho_dir = self.create_input_row(layout, 0, "Final Orthomosaic:",
                                                     "Select final orthomosaic results from 2.2...", is_dir=True)
        self.t2_s3_las_dir = self.create_input_row(layout, 1, "Final Point Cloud:",
                                                   "Select final point cloud results from 2.2...", is_dir=True)
        self.t2_s3_out = self.create_input_row(layout, 2, "Trait Extraction Directory:",
                                               "Path for comprehensive trait extraction...", is_dir=True)

        self.btn_t2_s3 = QPushButton("▶ Run 2.3 (Comprehensive Multi‑dimensional Trait Extraction)")
        self.btn_t2_s3.setEnabled(False)
        self.btn_t2_s3.clicked.connect(self.run_t2_s3)
        layout.addWidget(self.btn_t2_s3, 3, 0, 1, 3)
        self.tab2_sub_tabs.addTab(tab, "  2.3 Comprehensive Trait Extraction  ")

    # ================= Sync & validation for tab2 =================
    def setup_tab2_sync(self):
        def sync_text(source, target):
            if target.text() != source.text(): target.setText(source.text())

        self.s2_tif.textChanged.connect(lambda: sync_text(self.s2_tif, self.t2_s1_tif))
        self.t2_s1_tif.textChanged.connect(lambda: sync_text(self.t2_s1_tif, self.t2_s2_orig_tif))
        self.s2_las.textChanged.connect(lambda: sync_text(self.s2_las, self.t2_s1_las))

        for inp in [self.t2_s1_mask, self.t2_s1_tif, self.t2_s1_las, self.t2_s1_out]:
            inp.textChanged.connect(self.check_button_states_t2)
        for inp in [self.t2_s2_img_dir, self.t2_s2_las_dir, self.t2_s2_orig_tif, self.t2_s2_out]:
            inp.textChanged.connect(self.check_button_states_t2)
        for inp in [self.t2_s3_ortho_dir, self.t2_s3_las_dir, self.t2_s3_out]:
            inp.textChanged.connect(self.check_button_states_t2)

    def check_button_states_t2(self):
        self.btn_t2_s1.setEnabled(
            all(bool(t.text().strip()) for t in [self.t2_s1_mask, self.t2_s1_tif, self.t2_s1_las, self.t2_s1_out]))
        self.btn_t2_s2.setEnabled(all(bool(t.text().strip()) for t in
                                      [self.t2_s2_img_dir, self.t2_s2_las_dir, self.t2_s2_orig_tif, self.t2_s2_out]))
        self.btn_t2_s3.setEnabled(
            all(bool(t.text().strip()) for t in [self.t2_s3_ortho_dir, self.t2_s3_las_dir, self.t2_s3_out]))

    # ================= Tab switch events =================
    def on_main_tab_changed(self, index):
        if index == 1 and self.tab2_sub_tabs.currentIndex() == 0:
            self.show_tab2_initial_mask()

    def on_sub_tab_changed(self, index):
        if index == 0 and self.main_tabs.currentIndex() == 1:
            self.show_tab2_initial_mask()

    def show_tab2_initial_mask(self):
        mask_dir = self.t2_s1_mask.text()
        if mask_dir and os.path.exists(mask_dir):
            parent_dir = os.path.dirname(mask_dir)
            global_mask = os.path.join(parent_dir, "final_merged_mask.png")
            if os.path.exists(global_mask):
                self.load_and_render_single_image(global_mask)

    # ================= Combined grid & table rendering =================
    def load_and_render_combined_grids(self, arg1, arg2=None, arg3=None, arg4=None, max_display=9):
        # 自动兼容两种调用方式：
        # 1. 完整带标题调用: self.load_and_render_combined_grids("标题1", paths1, "标题2", paths2)
        # 2. 无标题调用: self.load_and_render_combined_grids(paths1, paths2)
        if isinstance(arg1, str) and isinstance(arg3, str):
            title1, paths1 = arg1, arg2
            title2, paths2 = arg3, arg4
        else:
            title1, title2 = None, None
            paths1, paths2 = arg1, arg2

        container = QWidget()
        layout = QVBoxLayout(container)

        def create_grid(title, paths):
            w = QWidget()
            gl = QGridLayout(w)

            start_row = 0
            # 只有在传入了 title 时，才创建标题 QLabel 并占用第 0 行
            if title:
                lbl = QLabel(title)
                lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #E6A23C; padding: 10px;")
                lbl.setAlignment(Qt.AlignCenter)
                gl.addWidget(lbl, 0, 0, 1, 3)
                start_row = 1

            r, c = start_row, 0
            for p in paths[:max_display]:
                pixmap = QPixmap(p)
                if not pixmap.isNull():
                    plbl = QLabel()
                    scaled = pixmap.scaled(180, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    plbl.setPixmap(scaled)
                    plbl.setAlignment(Qt.AlignCenter)
                    gl.addWidget(plbl, r, c)
                    c += 1
                    if c >= 3:
                        c = 0
                        r += 1
            return w

        if paths1: layout.addWidget(create_grid(title1, paths1))
        if paths2: layout.addWidget(create_grid(title2, paths2))
        self.img_scroll.setWidget(container)

    def load_and_render_table(self, title, csv_path):
        container = QWidget()
        layout = QVBoxLayout(container)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #67C23A; padding: 10px;")
        title_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_lbl)

        try:
            df = pd.read_csv(csv_path)
            table = QTableWidget()
            table.setRowCount(df.shape[0])
            table.setColumnCount(df.shape[1])
            table.setHorizontalHeaderLabels(df.columns)

            for i in range(df.shape[0]):
                for j in range(df.shape[1]):
                    val = df.iloc[i, j]
                    if isinstance(val, float):
                        val = f"{val:.4f}"
                    item = QTableWidgetItem(str(val))
                    item.setTextAlignment(Qt.AlignCenter)
                    table.setItem(i, j, item)

            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            table.setStyleSheet("""
                QTableWidget { background-color: #ffffff; color: #303133; gridline-color: #ebeef5; font-size: 12px; }
                QHeaderView::section { background-color: #f5f7fa; color: #606266; font-weight: bold; border: 1px solid #ebeef5; padding: 4px; }
            """)
            layout.addWidget(table)
        except Exception as e:
            err_lbl = QLabel(f"Cannot read table: {e}")
            err_lbl.setStyleSheet("color: red;")
            layout.addWidget(err_lbl)

        self.img_scroll.setWidget(container)

    # ================= Task completion callbacks (overrides) =================
    def on_task_finished(self, task_type, msg, btn):
        if task_type in ["step1", "step2", "step3"]:
            super().on_task_finished(task_type, msg, btn)
            if task_type == "step3":
                ind_mask = os.path.join(self.s3_out.text(), "individual_masks").replace('\\', '/')
                self.t2_s1_mask.setText(ind_mask)
                self.append_log(f"🔄 Auto‑forward: mask directory synced to [2.1 Single Tree Segmentation] -> {ind_mask}")

        elif task_type == "t2_s1":
            btn.setText("▶ Re-run")
            self.btn_stop.setEnabled(False)

            img_out = os.path.join(self.t2_s1_out.text(), "segmented_results").replace('\\', '/')
            las_out = os.path.join(self.t2_s1_out.text(), "cropped_pointclouds").replace('\\', '/')
            self.t2_s2_img_dir.setText(img_out)
            self.t2_s2_las_dir.setText(las_out)

            ortho_previews = glob.glob(os.path.join(img_out, "*.tif")) + glob.glob(os.path.join(img_out, "*.png"))
            if ortho_previews:
                self.load_and_render_grid(ortho_previews)

            self.check_button_states_t2()
            QMessageBox.information(self, "Execution Successful", msg)

        elif task_type == "t2_s2":
            btn.setText("▶ Re-run")
            self.btn_stop.setEnabled(False)

            final_orthos_dir = os.path.join(self.t2_s2_out.text(), "step5_final_orthos").replace('\\', '/')
            final_las_dir = os.path.join(self.t2_s2_out.text(), "step7_cleaned_pointcloud").replace('\\', '/')

            self.t2_s3_ortho_dir.setText(final_orthos_dir)
            self.t2_s3_las_dir.setText(final_las_dir)
            self.append_log(f"🔄 Data forwarded: clean single‑tree data passed to [2.3 Comprehensive Trait Extraction]...")

            self.tab2_sub_tabs.setCurrentIndex(2)

            ortho_previews = glob.glob(os.path.join(final_orthos_dir, "*.tif")) + glob.glob(
                os.path.join(final_orthos_dir, "*.png"))
            las_previews = glob.glob(os.path.join(final_las_dir, "las_preview_*.png"))

            if ortho_previews or las_previews:
                self.load_and_render_combined_grids(ortho_previews, las_previews)

            self.check_button_states_t2()
            QMessageBox.information(self, "Execution Successful", msg)

        elif task_type == "t2_s3":
            btn.setText("▶ Re-run")
            self.btn_stop.setEnabled(False)

            csv_path = os.path.join(self.t2_s3_out.text(), "Comprehensive_Traits_Report.csv")
            if os.path.exists(csv_path):
                self.load_and_render_table("📊 2.3 Extracted results: Comprehensive single‑tree trait report (19 indices)", csv_path)

            self.check_button_states_t2()
            QMessageBox.information(self, "Trait Extraction Completed", msg)

    # ================= Script injection for tab2 tasks =================
    def run_t2_s1(self):
        cmd = f"""
import os
import step2_divide_pointcloud
if __name__ == '__main__':
    out_img = os.path.join(r"{self.t2_s1_out.text()}", "segmented_results")
    out_las = os.path.join(r"{self.t2_s1_out.text()}", "cropped_pointclouds")
    step2_divide_pointcloud.batch_process(r"{self.t2_s1_mask.text()}", r"{self.t2_s1_tif.text()}", r"{self.t2_s1_las.text()}", out_img, out_las)
"""
        self.start_task("t2_s1", ENV_GEO, cmd, self.btn_t2_s1)

    def run_t2_s2(self):
        cmd = f"""
import os, glob
import step4_HSV_divide as s4
import step5_edge_remove as s5
import step6_crop_pointcloud as s6
import step7_remove_pc_ground as s7
import step7_remove_pc_top as s7_top

if __name__ == '__main__':
    base_out = r"{self.t2_s2_out.text()}"
    img_dir  = r"{self.t2_s2_img_dir.text()}"
    las_dir  = r"{self.t2_s2_las_dir.text()}"
    orig_tif = r"{self.t2_s2_orig_tif.text()}"

    print("\\n" + "="*50)
    print(">>> [1/5] Running Step 4: HSV segmentation and trait‑adaptive extraction...")
    s4_out = os.path.join(base_out, "step4_hsv_segmented")
    img_files = glob.glob(os.path.join(img_dir, "*.tif")) + glob.glob(os.path.join(img_dir, "*.png"))
    s4.process_batch(img_files, s4_out, min_tree_size_ratio=0.05, visualize=False)

    s4_masks     = os.path.join(s4_out, "masks")
    s4_tree_only = os.path.join(s4_out, "tree_only")

    print("\\n" + "="*50)
    print(">>> [2/5] Running Step 5: Morphological edge shrinking (2D RGB only) and largest connected component...")
    s5_out_masks  = os.path.join(base_out, "step5_final_masks")
    s5_out_orthos = os.path.join(base_out, "step5_final_orthos")
    # 2D RGB orthomosaic edge contraction for spectral/texture extraction
    s5.batch_process(s4_masks, s4_tree_only, s5_out_masks, s5_out_orthos, shrink_ratio=0.1, crop_ratio=0.9)

    print("\\n" + "="*50)
    print(">>> [3/5] Running Step 6: Point cloud cropping via unshrunk Step 4 orthomosaics...")
    s6_out_las = os.path.join(base_out, "step6_cropped_las")
    # Use unshrunk Step 4 orthomosaics to preserve full 3D canopy geometry
    s6.batch_process(s4_tree_only, orig_tif, las_dir, s6_out_las)

    print("\\n" + "="*50)
    print(">>> [4/5] Running Step 7: Ground point removal (threshold/RANSAC)...")
    s7_out_las = os.path.join(base_out, "step7_nonground_las")
    os.makedirs(s7_out_las, exist_ok=True)

    las_files = glob.glob(os.path.join(s6_out_las, "*.las"))
    for i, f in enumerate(las_files):
        out_f = os.path.join(s7_out_las, os.path.basename(f))
        s7.remove_ground_points(f, out_f, method='auto_threshold', auto_percentile=20)

    print("\\n" + "="*50)
    print(">>> [5/5] Running Step 7+ (High‑altitude denoising): DBSCAN‑based wire and outlier removal...")
    s7_top_out_las = os.path.join(base_out, "step7_cleaned_pointcloud")
    s7_top.batch_denoise_folder(s7_out_las, s7_top_out_las, eps=0.5)

    clean_las_files = glob.glob(os.path.join(s7_top_out_las, "*.las")) + glob.glob(os.path.join(s7_top_out_las, "*.laz"))
    for i, f in enumerate(clean_las_files):
        if i < 9:
            try:
                import laspy
                import matplotlib.pyplot as plt
                las = laspy.file.File(f, mode="r")
                plt.figure(figsize=(4,4))
                skip = max(1, int(len(las.x) / 50000))
                if skip > 0 and len(las.x) > 0:
                    plt.scatter(las.x[::skip], las.y[::skip], c=las.z[::skip], s=1, cmap='viridis')
                    plt.axis('equal'); plt.axis('off')
                    plt.savefig(os.path.join(s7_top_out_las, f"las_preview_{{i}}.png"), bbox_inches='tight')
                plt.close(); las.close()
            except:
                pass

    print("\\n✅ Tab2 (Morphological extraction + ground/top denoising) full pipeline completed!")
"""
        self.start_task("t2_s2", ENV_GEO, cmd, self.btn_t2_s2)

    def run_t2_s3(self):
        cmd = f"""
import os
import pandas as pd

ortho_dir = r"{self.t2_s3_ortho_dir.text()}"
las_dir   = r"{self.t2_s3_las_dir.text()}"
out_dir   = r"{self.t2_s3_out.text()}"
os.makedirs(out_dir, exist_ok=True)

def get_tid(filename): 
    return os.path.splitext(os.path.basename(filename))[0]

print("\\n" + "="*50)
print(">>> [1/5] Extracting Leaf Area Index (LAI)...")
import step8_LAI as s8_lai
lai_csv = os.path.join(out_dir, "temp_lai_results.csv")
s8_lai.process_point_clouds_and_calculate_lai(las_dir, lai_csv)
df_lai = pd.read_csv(lai_csv) if os.path.exists(lai_csv) else pd.DataFrame()
if not df_lai.empty:
    df_lai['tree_id'] = df_lai['filename'].apply(get_tid)
    df_lai = df_lai[['tree_id', 'lai']]

print(">>> [2/5] Extracting Max Height...")
import step8_max_height_calculator as s8_max_h
h_res = s8_max_h.batch_process_las_folder(las_dir)
df_height = pd.DataFrame(h_res)
if not df_height.empty:
    df_height['tree_id'] = df_height['las_filename'].apply(get_tid)
    df_height = df_height[['tree_id', 'max_height_m']]

print(">>> [3/5] Extracting spatial geometric features (volume, surface area, crown width, etc.)...")
import step8_multi_traits_calculator as s8_multi
m_res = s8_multi.batch_process_multi_traits(las_dir)
df_multi = pd.DataFrame(m_res)
if not df_multi.empty:
    df_multi['tree_id'] = df_multi['las_filename'].apply(get_tid)
    # 【修改点】：删除 east_west_crown 和 north_south_crown，保留后续模块中的对应特征
    df_multi = df_multi.drop(columns=['las_filename', 'status', 'east_west_crown', 'north_south_crown'], errors='ignore')

print(">>> [4/5] Extracting vegetation indices (6 visible‑light indices)...")
import step8_plant_index as s8_idx
s8_idx.process_folder(ortho_dir)
idx_csv = os.path.join(ortho_dir, "vegetation_indices_results", "all_vegetation_indices.csv")
df_index = pd.read_csv(idx_csv) if os.path.exists(idx_csv) else pd.DataFrame()
if not df_index.empty:
    df_index['tree_id'] = df_index['filename'].apply(get_tid)
    df_index = df_index.drop(columns=['filename'], errors='ignore')

print(">>> [5/5] Extracting texture and density features (and deduplication)...")
import step8_traits as s8_xing
xing_csv = os.path.join(out_dir, "temp_xingzhuang_results.csv")
s8_xing.batch_process(ortho_dir, las_dir, xing_csv)
df_xing = pd.read_csv(xing_csv) if os.path.exists(xing_csv) else pd.DataFrame()
if not df_xing.empty:
    # 【修改点】：增加删除 'crown_volume'，保留 multi_traits_calculator 中的体积特征
    df_xing = df_xing.drop(columns=['lai', 'tree_height', 'crown_volume'], errors='ignore')

print("\\n" + "="*50)
print(">>> [Merging] Combining 19 trait datasets...")
dfs = [df_lai, df_height, df_multi, df_index, df_xing]
final_df = None

for d in dfs:
    if d is not None and not d.empty:
        if final_df is None:
            final_df = d
        else:
            final_df = pd.merge(final_df, d, on='tree_id', how='outer')

if final_df is not None:
    cols = final_df.columns.tolist()
    cols.insert(0, cols.pop(cols.index('tree_id')))
    final_df = final_df.reindex(columns=cols)

    csv_path = os.path.join(out_dir, "Comprehensive_Traits_Report.csv")
    excel_path = os.path.join(out_dir, "Comprehensive_Traits_Report.xlsx")

    final_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    try:
        final_df.to_excel(excel_path, index=False)
        print(f"✅ 19 Multi‑dimensional traits successfully saved to Excel: {{excel_path}}")
    except Exception as e:
        print(f"⚠️ Could not save as Excel (openpyxl maybe missing), saved as CSV: {{csv_path}}")
else:
    print("❌ Merge failed, no valid data extracted.")
"""
        self.start_task("t2_s3", ENV_GEO, cmd, self.btn_t2_s3)


# ================= 4. Final extended window – Yield Analysis & Prediction (qt3.py) =================
class UltimateUAVEngine(AdvancedUAVEngine):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Citrus Crop Phenotypic Trait Intelligent Analysis System")

        self.init_tab3_panel()
        self.setup_tab3_sync()

    def init_tab3_panel(self):
        self.tab3_widget = QWidget()
        self.tab3_layout = QVBoxLayout(self.tab3_widget)
        self.tab3_layout.setContentsMargins(5, 10, 5, 5)

        self.tab3_sub_tabs = QTabWidget()
        self.tab3_sub_tabs.setObjectName("subTabs")

        self.init_t3_sub1()
        self.init_t3_sub2()

        self.tab3_layout.addWidget(self.tab3_sub_tabs)
        self.main_tabs.addTab(self.tab3_widget, "Yield Prediction")

    def init_t3_sub1(self):
        tab = QWidget()
        layout = QGridLayout(tab)

        self.t3_s1_csv = self.create_input_row(layout, 0, "Trait Data(CSV):",
                                               "Select trait data with yield labels...")
        self.t3_s1_out = self.create_input_row(layout, 1, "Model Training Directory:",
                                               "Path for model training...", is_dir=True)

        self.btn_t3_s1 = QPushButton("▶ Run 3.1 (Yield Model)")
        self.btn_t3_s1.setEnabled(False)
        self.btn_t3_s1.clicked.connect(self.run_t3_s1)
        layout.addWidget(self.btn_t3_s1, 2, 0, 1, 3)
        self.tab3_sub_tabs.addTab(tab, "  3.1 Yield Model  ")

    def init_t3_sub2(self):
        tab = QWidget()
        layout = QGridLayout(tab)

        self.t3_s2_model = self.create_input_row(layout, 0, "Model Weight (.pkl):",
                                                 "Select trained model from 3.1...")
        self.t3_s2_csv = self.create_input_row(layout, 1, "Trait Data(CSV):",
                                               "Select new trait data...")
        self.t3_s2_out = self.create_input_row(layout, 2, "Yield Prediction Directory:",
                                               "Path for yield prediction...", is_dir=True)

        self.btn_t3_s2 = QPushButton("▶ Run 3.2 (Yield Prediction)")
        self.btn_t3_s2.setEnabled(False)
        self.btn_t3_s2.clicked.connect(self.run_t3_s2)
        layout.addWidget(self.btn_t3_s2, 3, 0, 1, 3)
        self.tab3_sub_tabs.addTab(tab, "  3.2 Yield Prediction  ")

    # ================= Auto‑forwarding and sync for tab3 =================
    def setup_tab3_sync(self):
        def sync_text(source_text, target):
            if target.text() != source_text: target.setText(source_text)

        def sync_csv_from_t2():
            if hasattr(self, 't2_s3_out'):
                out_dir = self.t2_s3_out.text().strip()
                if out_dir:
                    csv_path = os.path.join(out_dir, "Comprehensive_Traits_Report.csv").replace('\\', '/')
                    sync_text(csv_path, self.t3_s1_csv)

        if hasattr(self, 't2_s3_out'):
            self.t2_s3_out.textChanged.connect(sync_csv_from_t2)

        def sync_model_from_train():
            train_out = self.t3_s1_out.text().strip()
            if train_out:
                model_path = os.path.join(train_out, "best_yield_model_nested.pkl").replace('\\', '/')
                sync_text(model_path, self.t3_s2_model)

        self.t3_s1_out.textChanged.connect(sync_model_from_train)

        self.t3_s1_csv.textChanged.connect(
            lambda text: self.load_and_render_table("📊 3.1 Training data preview", text.strip()) if (
                    text.strip() and os.path.exists(text.strip()) and text.strip().lower().endswith('.csv')) else None)
        self.t3_s2_csv.textChanged.connect(
            lambda text: self.load_and_render_table("📊 3.2 Prediction data preview", text.strip()) if (
                    text.strip() and os.path.exists(text.strip()) and text.strip().lower().endswith('.csv')) else None)

        for inp in [self.t3_s1_csv, self.t3_s1_out]:
            inp.textChanged.connect(self.check_button_states_t3)
        for inp in [self.t3_s2_model, self.t3_s2_csv, self.t3_s2_out]:
            inp.textChanged.connect(self.check_button_states_t3)

    def check_button_states_t3(self):
        self.btn_t3_s1.setEnabled(all(bool(t.text().strip()) for t in [self.t3_s1_csv, self.t3_s1_out]))
        self.btn_t3_s2.setEnabled(
            all(bool(t.text().strip()) for t in [self.t3_s2_model, self.t3_s2_csv, self.t3_s2_out]))

    # ================= Task completion callbacks for tab3 =================
    def on_task_finished(self, task_type, msg, btn):
        if task_type not in ["t3_s1", "t3_s2"]:
            super().on_task_finished(task_type, msg, btn)
            if task_type == "t2_s3":
                csv_path = os.path.join(self.t2_s3_out.text(), "Comprehensive_Traits_Report.csv").replace('\\', '/')
                self.t3_s1_csv.setText(csv_path)

        elif task_type == "t3_s1":
            btn.setText("▶ Re-run")
            self.btn_stop.setEnabled(False)
            scatter_path = os.path.join(self.t3_s1_out.text(), "yield_prediction_scatter_nested_best.png")
            if not os.path.exists(scatter_path):
                scatter_path = os.path.join(self.t3_s1_out.text(), "yield_prediction_scatter_best.png")
            bar_path = os.path.join(self.t3_s1_out.text(), "yield_incremental_nested_cv_lineplot.png")
            if not os.path.exists(bar_path):
                bar_path = os.path.join(self.t3_s1_out.text(), "yield_incremental_cv_lineplot.png")
            if os.path.exists(scatter_path) and os.path.exists(bar_path):
                self.load_and_render_side_by_side(
                    "🏆 3.1 Training results: Best model evaluation (5×5 Nested CV)",
                    bar_path,
                    scatter_path
                )
            elif os.path.exists(scatter_path):
                self.load_and_render_single_image(scatter_path, "🏆 3.1 Training results: Optimal model prediction scatter")
            elif os.path.exists(bar_path):
                self.load_and_render_single_image(bar_path, "🏆 3.1 Training results: Feature-incremental CV line plot")
            model_path = os.path.join(self.t3_s1_out.text(), "best_yield_model_nested.pkl").replace('\\', '/')
            if not os.path.exists(model_path):
                model_path = os.path.join(self.t3_s1_out.text(), "best_yield_model.pkl").replace('\\', '/')
            if os.path.exists(model_path):
                self.t3_s2_model.setText(model_path)
            self.check_button_states_t3()
            QMessageBox.information(self, "Yield Training Completed", msg)

    # ================= Script injection for tab3 tasks =================
    def run_t3_s1(self):
        out_dir_repr = repr(self.t3_s1_out.text().strip())
        in_csv_repr = repr(self.t3_s1_csv.text().strip())
        cmd = f"""
import os
import matplotlib
matplotlib.use('Agg')
import pandas as pd

out_dir = {out_dir_repr}
in_csv = {in_csv_repr}
os.makedirs(out_dir, exist_ok=True)

# 自动兼容 utf-8-sig（2.3步骤输出）与 gbk（Excel编辑）编码，防止 BOM 污染 tree_id 列名
orig_read_csv = pd.read_csv
def safe_read_csv(filepath_or_buffer, *args, **kwargs):
    if isinstance(filepath_or_buffer, str) and os.path.exists(filepath_or_buffer):
        with open(filepath_or_buffer, 'rb') as f:
            head = f.read(3)
        if head == b'\\xef\\xbb\\xbf':
            kwargs['encoding'] = 'utf-8-sig'
        try:
            return orig_read_csv(filepath_or_buffer, *args, **kwargs)
        except UnicodeDecodeError:
            kwargs['encoding'] = 'utf-8-sig' if kwargs.get('encoding') == 'gbk' else 'gbk'
            return orig_read_csv(filepath_or_buffer, *args, **kwargs)
    return orig_read_csv(filepath_or_buffer, *args, **kwargs)
pd.read_csv = safe_read_csv

import step9_yield_train

if __name__ == '__main__':
    print(">>> [Step 9] Launching nested CV yield prediction TRAINING script...")
    step9_yield_train.BASE_DIR = out_dir
    step9_yield_train.INPUT_CSV = in_csv
    step9_yield_train.main()
"""
        self.start_task("t3_s1", ENV_GEO, cmd, self.btn_t3_s1)

    def run_t3_s2(self):
        cmd = f"""
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import runpy
import os

out_dir = r"{self.t3_s2_out.text()}"
os.makedirs(out_dir, exist_ok=True)

orig_load = joblib.load
def patched_load(filename, *args, **kwargs):
    if isinstance(filename, str) and filename.endswith('.pkl'):
        return orig_load(r"{self.t3_s2_model.text()}", *args, **kwargs)
    return orig_load(filename, *args, **kwargs)
joblib.load = patched_load

orig_read_csv = pd.read_csv
def patched_read_csv(filepath_or_buffer, *args, **kwargs):
    if isinstance(filepath_or_buffer, str) and filepath_or_buffer.endswith('.csv'):
        return orig_read_csv(r"{self.t3_s2_csv.text()}", *args, **kwargs)
    return orig_read_csv(filepath_or_buffer, *args, **kwargs)
pd.read_csv = patched_read_csv

orig_to_csv = pd.DataFrame.to_csv
def patched_to_csv(self, path_or_buf, *args, **kwargs):
    if isinstance(path_or_buf, str) and path_or_buf.endswith('.csv'):
        basename = os.path.basename(path_or_buf)
        target_path = os.path.join(out_dir, basename).replace('\\\\', '/')
        return orig_to_csv(self, target_path, *args, **kwargs)
    return orig_to_csv(self, path_or_buf, *args, **kwargs)
pd.DataFrame.to_csv = patched_to_csv

orig_savefig = plt.savefig
def patched_savefig(fname, *args, **kwargs):
    basename = os.path.basename(fname)
    target_path = os.path.join(out_dir, basename).replace('\\\\', '/')
    return orig_savefig(target_path, *args, **kwargs)
plt.savefig = patched_savefig

print(">>> [Advanced decoupling] Redirecting paths for yield prediction INFERENCE script...")
runpy.run_path("step9_yield_infer.py", run_name="__main__")
"""
        self.start_task("t3_s2", ENV_GEO, cmd, self.btn_t3_s2)



# UI-only extension. All original computation classes remain above, unchanged.
class AirStyleUAVEngine(UltimateUAVEngine):
    """AirMeasurer-inspired layout for the existing eight-step pipeline."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle('MCSC-SAM | Citrus Crop Phenotypic Trait Intelligent Analysis System')
        self.resize(1580, 1000)
        self.setMinimumSize(1100, 760)
        self._rebuild_workspace()
        self._apply_air_theme()

    def apply_styles(self):
        # The final theme is applied after reparenting all original controls.
        pass

    def _rebuild_workspace(self):
        # Reparent existing controls: their values, signals and slots are retained.
        old_root = self.takeCentralWidget()
        root = QWidget()
        root.setObjectName('workspace')
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 12, 16, 0)
        outer.setSpacing(10)
        self.setCentralWidget(root)

        header = QWidget()
        header.setObjectName('header')
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 10, 16, 10)
        brand = QLabel('MCSC<span style="color:#1eaa91;">–SAM</span>')
        brand.setObjectName('brand')
        brand.setMinimumWidth(160)
        brand.setToolTip('Citrus Crop Phenotypic Trait Intelligent Analysis System')
        header_layout.addWidget(brand)
        self.ortho_summary = QLineEdit()
        self.ortho_summary.setReadOnly(True)
        self.ortho_summary.setPlaceholderText('Select orthomosaic...')
        self.weights_summary = QLineEdit()
        self.weights_summary.setReadOnly(True)
        self.weights_summary.setPlaceholderText('Configure model weights...')
        self.output_root = QLineEdit()
        self.output_root.setPlaceholderText('Select output root...')
        self.output_root.editingFinished.connect(self._set_output_root)
        self._input_groups = []
        groups = [
            ('01  Orthomosaic', [
                ('PNG · Citrus orchard image', self.s1_png, 'image', None),
                ('TIF · Citrus orchard orthomosaic', self.s2_tif, 'tif', None),
            ]),
            ('02  Point cloud', [
                ('1.2 · Citrus orchard point cloud', self.s2_las, 'las', (0, 1)),
                ('2.1 · Citrus orchard point cloud', self.t2_s1_las, 'las', (1, 0)),
            ]),
            ('03  Weights', [
                ('1.1 / 1.3 · YOLO weights', self.s1_yolo, 'pt', (0, 0)),
                ('1.3 · SAM weights', self.s3_sam1_ft, 'pth', (0, 2)),
                ('3.2 · Prediction trait data', self.t3_s2_csv, 'csv', (2, 1)),
            ]),
            ('04  Output', [
                ('Path', self.output_root, 'root', None),
                ('1.1 · YOLO detection output', self.s1_out, 'dir', (0, 0)),
                ('1.2 · Point cloud cropping output', self.s2_out, 'dir', (0, 1)),
                ('1.3 · MCSC-SAM segmentation output', self.s3_out, 'dir', (0, 2)),
                ('2.1 · Individual-tree segmentation output', self.t2_s1_out, 'dir', (1, 0)),
                ('2.2 · Post-processing output', self.t2_s2_out, 'dir', (1, 1)),
                ('2.3 · Trait extraction output', self.t2_s3_out, 'dir', (1, 2)),
                ('3.1 · Yield training output', self.t3_s1_out, 'dir', (2, 0)),
                ('3.2 · Yield prediction output', self.t3_s2_out, 'dir', (2, 1)),
            ]),
        ]
        for title, entries in groups:
            header_layout.addWidget(self._dropdown_card(title, entries), 1)
        for field in [self.s1_png, self.s2_tif, self.s1_yolo, self.s3_sam1_ft, self.t3_s2_model]:
            field.textChanged.connect(self._update_input_summary)
        action = QWidget()
        action_layout = QVBoxLayout(action)
        action_layout.setContentsMargins(10, 0, 0, 0)
        # action_layout.addWidget(QLabel('Run current step'))
        self.quick_run = QPushButton('Start')
        self.quick_run.setObjectName('primary')
        self.quick_run.clicked.connect(self._run_selected_step)
        action_layout.addWidget(self.quick_run)
        header_layout.addWidget(action)
        outer.addWidget(header)

        self.main_tabs.setParent(root)
        self.main_tabs.setTabText(0, 'a)  MCSC-SAM segmentation')
        self.main_tabs.setTabText(1, 'b)  Tree processing and trait extraction')
        self.main_tabs.setTabText(2, 'c)  Yield modeling and prediction')
        self.main_tabs.tabBar().setExpanding(True)
        self.main_tabs.setMinimumHeight(165)
        self._detail_widgets = []
        self._step_hints = {}
        for tabs, titles in [
            (self.seg_tabs, ['1.1  YOLO initial detection', '1.2  Point cloud cropping', '1.3  MCSC-SAM segmentation']),
            (self.tab2_sub_tabs, ['2.1  Individual-tree mask segmentation', '2.2  Post-processing', '2.3  Comprehensive trait extraction']),
            (self.tab3_sub_tabs, ['3.1  Yield model training', '3.2  Yield prediction']),
        ]:
            tabs.tabBar().setExpanding(True)
            for i, title in enumerate(titles):
                tabs.setTabText(i, title)
                page = tabs.widget(i)
                grid = page.layout()
                grid.setColumnStretch(1, 1)
                grid.setContentsMargins(18, 10, 18, 10)
                grid.setVerticalSpacing(6)
                # Let long original English labels fit without truncation.
                for label in page.findChildren(QLabel):
                    label.setFixedWidth(235)
                for j in range(grid.count()):
                    widget = grid.itemAt(j).widget()
                    if widget is not None:
                        self._detail_widgets.append(widget)
                        widget.hide()
                hint = QLabel('PNG: steps 1.1 / 1.3. TIF: steps 1.2 / 1.3 / 2.1 / 2.2. Select and retain each file independently; intermediate results are forwarded automatically.')
                hint.setWordWrap(True)
                self._step_hints[page] = hint
                grid.addWidget(hint, grid.rowCount(), 0, 1, 3)
            tabs.currentChanged.connect(self._sync_quick_run)

        self.workspace_splitter = QSplitter(Qt.Vertical)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.addWidget(self.main_tabs)
        self.right_group.setParent(root)
        self.right_group.setTitle('Image and result preview')
        self.right_group.setMinimumHeight(180)
        self.img_scroll.setStyleSheet('background: #ffffff; border: none;')
        self.workspace_splitter.addWidget(self.right_group)
        self.workspace_splitter.setStretchFactor(0, 0)
        self.workspace_splitter.setStretchFactor(1, 1)
        self.workspace_splitter.setSizes([165, 625])
        outer.addWidget(self.workspace_splitter, 1)

        console_bar = QHBoxLayout()
        self.toggle_log = QPushButton('Show log')
        self.toggle_log.setObjectName('secondary')
        self.toggle_log.setCheckable(True)
        self.toggle_log.toggled.connect(self._toggle_console)
        console_bar.addWidget(self.toggle_log)
        self.task_status = QLabel('Ready - Configure inputs above and select a step')
        console_bar.addWidget(self.task_status, 1)
        self.btn_stop.setParent(root)
        self.btn_stop.setText('Stop current task')
        console_bar.addWidget(self.btn_stop)
        outer.addLayout(console_bar)
        self.log_browser.setParent(root)
        self.log_browser.setMinimumHeight(100)
        self.log_browser.setMaximumHeight(180)
        outer.addWidget(self.log_browser)
        self.log_browser.hide()

        footer = QLabel('MCSC-SAM    |    Citrus Crop Phenotypic Trait Intelligent Analysis System'
                        '                                      '
                        'IMAGE  ·  POINT CLOUD  ·  TRAITS  ·  YIELD')
        footer.setObjectName('footer')
        outer.addWidget(footer)
        old_root.deleteLater()
        self.set_empty_visualization('Images and analysis results will appear here\n\n'
                                     'Select the orthomosaic, point cloud, weights and save path above, then click start.')
        self.main_tabs.currentChanged.connect(self._sync_quick_run)
        # Mirror existing enable/disable logic; never bypass original validation.
        from PyQt5.QtCore import QTimer
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._sync_quick_run)
        self._ui_timer.start(200)
        self._sync_quick_run()
        self._update_input_summary()
        self._bind_generated_inputs()

    def _dropdown_card(self, title, entries):
        from PyQt5.QtWidgets import QComboBox, QSizePolicy
        card = QWidget()
        card.setMinimumWidth(0)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel(title))
        combo = QComboBox()
        combo.setMinimumWidth(0)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(10)
        for name, source, kind, step in entries:
            combo.addItem(name + '  ▾')
        layout.addWidget(combo)
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setMinimumWidth(50)
        edit.setPlaceholderText('Enter a path or browse...')
        row.addWidget(edit, 1)
        browse = QPushButton('…')
        browse.setObjectName('browse_btn')
        browse.setFixedWidth(34)
        row.addWidget(browse)
        layout.addLayout(row)
        def refresh(*_):
            name, source, kind, step = entries[combo.currentIndex()]
            edit.blockSignals(True)
            edit.setText(source.text())
            edit.setReadOnly(kind == 'ortho')
            edit.setToolTip(source.text() or name)
            edit.setPlaceholderText('Enter a path or browse...')
            edit.blockSignals(False)
            combo.setToolTip(name)
            browse.setToolTip('Select folder' if kind in ('dir', 'root') else 'Select file')
        def changed(text):
            source = entries[combo.currentIndex()][1]
            if source.text() != text:
                source.setText(text)
        def commit():
            if entries[combo.currentIndex()][2] == 'root':
                self._set_output_root()
        def choose():
            name, source, kind, step = entries[combo.currentIndex()]
            if kind in ('dir', 'root'):
                path = QFileDialog.getExistingDirectory(self, name, source.text())
            else:
                filters = {
                    'image': 'Detection image (*.png)', 'tif': 'Georeferenced image (*.tif *.tiff)',
                    'las': 'Point cloud (*.las)', 'pt': 'YOLO weights (*.pt)',
                    'pth': 'Fine-tuned SAM weights (*.pth *.pt)', 'csv': 'Trait data (*.csv)',
                    'pkl': 'Yield model (*.pkl)',
                }
                path, _ = QFileDialog.getOpenFileName(self, name, source.text(),
                                                     filters.get(kind, 'All files (*)') + ';;All files (*)')
            if path:
                source.setText(path.replace('\\', '/'))
                if kind == 'root':
                    self._set_output_root()
        combo.currentIndexChanged.connect(refresh)
        edit.textChanged.connect(changed)
        edit.editingFinished.connect(commit)
        browse.clicked.connect(choose)
        for _, source, _, _ in entries:
            source.textChanged.connect(refresh)
        refresh()
        self._input_groups.append((combo, edit, browse, entries))
        return card

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, 'Select output location', self.output_root.text())
        if path:
            self.output_root.setText(path.replace('\\', '/'))
            self._set_output_root()

    def _set_output_root(self):
        root = self.output_root.text().strip()
        assignments = [
            (self.s1_out, '01_yolo'), (self.s2_out, '02_pointcloud'),
            (self.s3_out, '03_mcsc_sam'), (self.t2_s1_out, '04_single_tree'),
            (self.t2_s2_out, '05_postprocess'), (self.t2_s3_out, '06_traits'),
            (self.t3_s1_out, '07_yield_train'), (self.t3_s2_out, '08_yield_predict'),
        ]
        for field, folder in assignments:
            field.setText(os.path.join(root, folder).replace('\\', '/') if root else '')
        # Predictable intermediate directories allow either sequential processing
        # or resuming an existing output folder, without changing algorithm code.
        for target, source, suffix in [
            (self.s2_mask, self.s1_out, 'masks'),
            (self.s3_las_dir, self.s2_out, 'cropped_pointclouds'),
            (self.t2_s1_mask, self.s3_out, 'individual_masks'),
            (self.t2_s2_img_dir, self.t2_s1_out, 'segmented_results'),
            (self.t2_s2_las_dir, self.t2_s1_out, 'cropped_pointclouds'),
            (self.t2_s3_ortho_dir, self.t2_s2_out, 'step5_final_orthos'),
            (self.t2_s3_las_dir, self.t2_s2_out, 'step7_cleaned_pointcloud'),
            (self.t3_s1_csv, self.t2_s3_out, 'Comprehensive_Traits_Report.csv'),
            (self.t3_s2_model, self.t3_s1_out, 'best_yield_model_nested.pkl'),
        ]:
            target.setText(os.path.join(source.text(), suffix).replace('\\', '/') if root else '')
        self._sync_quick_run()

    def _bind_generated_inputs(self):
        # Follow each producing step's actual output path, including individually
        # chosen folders. No requirement to use the optional common root.
        self._generated_links = [
            (self.s2_mask, self.s1_out, 'masks'),
            (self.s3_las_dir, self.s2_out, 'cropped_pointclouds'),
            (self.t2_s1_mask, self.s3_out, 'individual_masks'),
            (self.t2_s2_img_dir, self.t2_s1_out, 'segmented_results'),
            (self.t2_s2_las_dir, self.t2_s1_out, 'cropped_pointclouds'),
            (self.t2_s3_ortho_dir, self.t2_s2_out, 'step5_final_orthos'),
            (self.t2_s3_las_dir, self.t2_s2_out, 'step7_cleaned_pointcloud'),
            (self.t3_s1_csv, self.t2_s3_out, 'Comprehensive_Traits_Report.csv'),
            (self.t3_s2_model, self.t3_s1_out, 'best_yield_model_nested.pkl'),
        ]
        for target, source, suffix in self._generated_links:
            def sync(*_, target=target, source=source, suffix=suffix):
                folder = source.text().strip()
                value = os.path.join(folder, suffix).replace('\\', '/') if folder else ''
                if target.text() != value:
                    target.setText(value)
            source.textChanged.connect(sync)
            sync()

    def _update_input_summary(self, *_):
        paths = [f.text() for f in [self.s1_png, self.s2_tif] if f.text()]
        self.ortho_summary.setText(' / '.join(os.path.basename(p) for p in paths))
        self.ortho_summary.setToolTip('\n'.join(paths) or 'Select an orthomosaic; match PNG / TIF files with the same name in the same folder.')
        weights = [(name, field.text()) for name, field in [
            ('YOLO', self.s1_yolo), ('SAM', self.s3_sam1_ft), ('Yield model', self.t3_s2_model)] if field.text()]
        self.weights_summary.setText(' / '.join(name for name, _ in weights))
        self.weights_summary.setToolTip('\n'.join(name + ': ' + path for name, path in weights))

    def _source_card(self, title, source, tip):
        card = QWidget()
        card.setObjectName('sourceCard')
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 0, 12, 0)
        label = QLabel(title + '  ⓘ')
        label.setToolTip(tip)
        layout.addWidget(label)
        row = QHBoxLayout()
        field = QLineEdit(source.text())
        field.setPlaceholderText('Select file…')
        field.setMinimumWidth(80)
        field.setToolTip(tip)
        def set_if_changed(target, text):
            if target.text() != text:
                target.setText(text)
        field.textChanged.connect(lambda text: set_if_changed(source, text))
        source.textChanged.connect(lambda text: set_if_changed(field, text))
        row.addWidget(field, 1)
        browse = QPushButton('…')
        browse.setObjectName('browse_btn')
        browse.setFixedWidth(34)
        browse.setToolTip(tip)
        def choose_file():
            path, _ = QFileDialog.getOpenFileName(self, title)
            if path:
                field.setText(path.replace('\\', '/'))
        browse.clicked.connect(choose_file)
        row.addWidget(browse)
        layout.addLayout(row)
        return card

    def _selected_button(self):
        choices = [
            (self.seg_tabs, [self.btn_s1, self.btn_s2, self.btn_s3]),
            (self.tab2_sub_tabs, [self.btn_t2_s1, self.btn_t2_s2, self.btn_t2_s3]),
            (self.tab3_sub_tabs, [self.btn_t3_s1, self.btn_t3_s2]),
        ]
        tabs, buttons = choices[self.main_tabs.currentIndex()]
        return buttons[tabs.currentIndex()]

    def _current_requirements(self):
        tabs = [self.seg_tabs, self.tab2_sub_tabs, self.tab3_sub_tabs][self.main_tabs.currentIndex()]
        page = tabs.currentWidget()
        grid = page.layout()
        descriptions = {
            self.s1_png: 'PNG orthomosaic', self.s3_png: 'PNG orthomosaic',
            self.s2_tif: 'TIF orthomosaic', self.s3_tif: 'TIF orthomosaic',
            self.s1_yolo: 'YOLO weights', self.s3_yolo: 'YOLO weights',
            self.s3_sam1_ft: 'SAM weights',
            self.s3_out: '1.3 Output path',
            self.s3_las_dir: 'Cropped point cloud from step 1.2',
            self.s2_mask: 'Masks from step 1.1',
            self.t2_s1_mask: 'Individual-tree masks from step 1.3',
            self.t2_s2_img_dir: 'Image folder generated by step 2.1',
            self.t2_s2_las_dir: 'Point cloud folder generated by step 2.1',
            self.t2_s3_ortho_dir: 'Final image folder generated by step 2.2',
            self.t2_s3_las_dir: 'Final point cloud folder generated by step 2.2',
            self.t3_s1_csv: 'Trait table generated by step 2.3',
            self.t3_s2_model: 'Yield model generated by step 3.1',
        }
        requirements = []
        for row in range(grid.rowCount()):
            item = grid.itemAtPosition(row, 1)
            if item is None or not isinstance(item.widget(), QLineEdit):
                continue
            field = item.widget()
            label_item = grid.itemAtPosition(row, 0)
            label = label_item.widget().text() if label_item else 'Input parameter'
            requirements.append((descriptions.get(field, label), field))
        return page, requirements

    def _sync_quick_run(self, *_):
        for tabs in [self.main_tabs, self.seg_tabs, self.tab2_sub_tabs, self.tab3_sub_tabs]:
            tabs.tabBar().setFixedWidth(max(100, tabs.width() - 4))
        page, requirements = self._current_requirements()
        missing = [name for name, field in requirements if not field.text().strip()]
        button = self._selected_button()
        worker = getattr(self, 'worker', None)
        running = bool(worker and worker.isRunning())
        self.quick_run.setEnabled(button.isEnabled() and not running and not missing)
        details = '\n'.join(name + ': ' + (field.text() or 'Not set') for name, field in requirements)
        self.quick_run.setToolTip(details)
        hint = self._step_hints[page]
        hint.setToolTip(details)
        if running:
            message = 'Task running. Check the log for progress.'
        elif missing:
            message = 'Cannot start. Missing: ' + '; '.join(missing)
        else:
            message = 'All parameters are filled in. Automatically linked inputs must exist as outputs from previous steps.'
            if button == self.btn_s3:
                message += '\nPoint cloud cluster folder used by step 1.3: ' + self.s3_las_dir.text()
        hint.setText(message)
        hint.setStyleSheet('color: #b45309;' if missing else 'color: #334155;')
        self.task_status.setText('Running - Open the log to view progress' if running else
                                 ('%d required input(s) missing; see the message below the step tabs' % len(missing) if missing else 'All parameters for this step are filled in'))

    def _run_selected_step(self):
        self._selected_button().click()
        self._sync_quick_run()

    def _toggle_console(self, visible):
        self.log_browser.setVisible(visible)
        self.toggle_log.setText('Hide log' if visible else 'Show log')

    def _apply_air_theme(self):
        self.setStyleSheet('''
            QWidget { font-family: "Microsoft YaHei", "Segoe UI";
                font-size: 12px; color: #334155; }
            QMainWindow, QWidget#workspace { background: #f1f5f7; }
            QWidget#header { background: white; border: 1px solid #dce5ea;
                border-radius: 6px; }
            QLabel#brand { color: #2085aa; font-size: 27px; font-weight: bold; }
            QLabel#footer { color: #78909c; font-size: 11px; padding: 10px 0;
                border-top: 1px solid #dce5ea; }
            QTabWidget#mainTabs::pane { background: white; border: 1px solid #dce5ea; }
            QTabWidget#mainTabs > QTabBar::tab {
                background: #e9eef1; padding: 13px 28px; color: #607581;
                border: 1px solid #dce5ea; font-size: 14px; }
            QTabWidget#mainTabs > QTabBar::tab:selected {
                color: #147d98; background: white; border-top: 3px solid #1c9eb5; }
            QTabWidget#subTabs::pane { border: none; background: white; }
            QTabWidget#subTabs > QTabBar::tab {
                background: #f4f7f9; padding: 9px 22px; color: #6c7e89;
                border-bottom: 2px solid #e5ebef; }
            QTabWidget#subTabs > QTabBar::tab:selected {
                background: #edf8f8; color: #138b91; border-bottom: 2px solid #20a39e; }
            QGroupBox { background: white; border: 1px solid #dce5ea;
                border-radius: 4px; margin-top: 12px; padding-top: 12px; }
            QGroupBox::title { subcontrol-origin: margin; left: 14px;
                padding: 0 7px; color: #537580; }
            QComboBox { background: #f2f8fa; color: #276a7b; border: 1px solid #ccd9e0;
                border-radius: 3px; padding: 6px 24px 6px 8px; min-height: 18px; }
            QComboBox::drop-down { width: 22px; border: none; }
            QComboBox QAbstractItemView { background: white; color: #334155;
                selection-background-color: #dff1f4; selection-color: #146e82; padding: 4px; }
            QLineEdit { background: white; color: #334155; border: 1px solid #ccd9e0;
                border-radius: 3px; padding: 6px 8px; min-height: 18px; }
            QLineEdit:focus { border: 1px solid #24a0b2; background: #fcffff; }
            QPushButton { background: #229cb1; color: white; border: none;
                border-radius: 3px; padding: 8px 14px; min-height: 18px; }
            QPushButton:hover { background: #18869a; }
            QPushButton:pressed { background: #126c7c; }
            QPushButton:disabled { background: #e3eaee; color: #97a7af; }
            QPushButton#primary { background: #1a9a82; min-width: 110px; }
            QPushButton#primary:hover { background: #13856f; }
            QPushButton#primary:disabled { background: #e3eaee; color: #97a7af; }
            QPushButton#browse_btn, QPushButton#secondary {
                background: #eef3f6; color: #52727f; border: 1px solid #d6e1e6; }
            QPushButton#browse_btn:hover, QPushButton#secondary:hover { background: #deedf0; }
            QPushButton#stop_btn { background: #fff0ee; color: #c65d52;
                border: 1px solid #efd4ce; }
            QPushButton#stop_btn:disabled { color: #bdb0ad; background: #f7f4f3; }
            QTextBrowser { background: #f8fbfc; color: #415a68; padding: 8px;
                border: 1px solid #dce5ea; font-family: Consolas; }
            QScrollArea { background: white; border: none; }
            QSplitter::handle { background: #e4ecef; height: 5px; }
            QToolTip { background: white; color: #334155; border: 1px solid #cbd5df; padding: 6px; }
        ''')


if __name__ == '__main__':
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = AirStyleUAVEngine()
    window.show()
    sys.exit(app.exec_())