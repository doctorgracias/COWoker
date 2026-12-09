import csv

import json

import os

import queue

import re

import threading

import time

from datetime import datetime

from pathlib import Path

import tkinter as tk

from tkinter import filedialog, messagebox, simpledialog



import cv2

import numpy as np

import yaml

from PIL import Image, ImageTk

from ultralytics import YOLO





                                   

BASE_DIR = Path(__file__).resolve().parent



                                                               

MODEL_PATH = BASE_DIR / "runs" / "detect" / "cow_project" / "train_run" / "weights" / "best.pt"

DATA_YAML = BASE_DIR / "data.yaml"

DATASET_DIR = BASE_DIR / "dataset"



VIDEO_OUTPUT_DIR = BASE_DIR / "processed_videos"

HARD_CASES_DIR = BASE_DIR / "hard_cases"

METRICS_FILE = BASE_DIR / "metrics_history.csv"

EVENTS_FILE = BASE_DIR / "exit_events.csv"



CONFIDENCE = 0.15

TRACKER_CONFIG = "bytetrack.yaml"





class CowDetectorApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Детекция коров в коровнике")

        self.root.geometry("940x820")

        self.root.configure(bg="#f0f0f0")

        self.root.minsize(900, 760)



        self.current_image_ref = None

        self.current_raw_frame = None

        self.current_processed_frame = None



        self.current_model_path = self._find_model_path()

        self.model = None



                                 

        self.video_path = None

        self.video_running = False

        self.video_thread = None

        self.video_queue = queue.Queue()

        self.stop_event = threading.Event()

        self.pause_event = threading.Event()

        self.pause_event.set()



                                                                

                          

        self.roi = None

        self.selecting_roi = False

        self.roi_start = None

        self.display_scale = 1.0

        self.display_offset_x = 0

        self.display_offset_y = 0



        self.event_records = []

        self.busy_task = False



        self.load_model()

        self.setup_ui()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.root.after(50, self.poll_video_queue)



    def _find_model_path(self):

        candidates = [

            MODEL_PATH,

            BASE_DIR / "best.pt",

        ]

        for candidate in candidates:

            if candidate.exists():

                return candidate

        return MODEL_PATH



    def load_model(self):

        """Загружает обученную модель."""

        try:

            if self.current_model_path.exists():

                print(f"[INFO] Загрузка обученной модели: {self.current_model_path}")

                self.model = YOLO(str(self.current_model_path))

            else:

                print("[WARN] best.pt не найден. Пробую стандартную YOLOv8n.")

                self.current_model_path = BASE_DIR / "yolov8n.pt"

                self.model = YOLO("yolov8n.pt")

        except Exception as exc:

            print(f"[ERROR] Ошибка загрузки модели: {exc}")

            messagebox.showerror("Ошибка модели", str(exc))

            self.model = None



    def setup_ui(self):
        self.root.title("Cattle Vision | Система мониторинга")
        self.root.geometry("1360x900")
        self.root.minsize(1120, 760)
        self.root.configure(bg="#0b1220")

        bg = "#0b1220"
        panel = "#111c2e"
        panel_alt = "#162338"
        border = "#24344d"
        text = "#e7eef8"
        muted = "#91a2ba"
        green = "#35c98a"
        blue = "#4b9cff"
        red = "#ef626c"

        def make_button(parent, title, command, color=panel_alt, fg=text, width=None):
            return tk.Button(
                parent,
                text=title,
                command=command,
                font=("Segoe UI", 9, "bold"),
                bg=color,
                fg=fg,
                activebackground=color,
                activeforeground=fg,
                relief="flat",
                bd=0,
                padx=13,
                pady=10,
                cursor="hand2",
                width=width,
                highlightthickness=0
            )

        shell = tk.Frame(self.root, bg=bg)
        shell.pack(fill="both", expand=True)

        sidebar = tk.Frame(shell, bg="#0e1929", width=236)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg="#0e1929")
        brand.pack(fill="x", padx=22, pady=(25, 30))

        tk.Label(
            brand, text="CV", font=("Segoe UI", 17, "bold"),
            bg=green, fg="#071a16", width=2, height=1
        ).pack(anchor="w", pady=(0, 12))

        tk.Label(
            brand, text="CATTLE VISION", font=("Segoe UI", 12, "bold"),
            bg="#0e1929", fg=text
        ).pack(anchor="w")

        tk.Label(
            brand, text="СИСТЕМА МОНИТОРИНГА", font=("Segoe UI", 7, "bold"),
            bg="#0e1929", fg=muted
        ).pack(anchor="w", pady=(4, 0))

        tk.Label(
            sidebar, text="РАБОЧЕЕ ПРОСТРАНСТВО",
            font=("Segoe UI", 7, "bold"), bg="#0e1929", fg="#63758f"
        ).pack(anchor="w", padx=22, pady=(0, 10))

        self.btn_load_photo = make_button(
            sidebar, "＋  Загрузить фото", self.load_image, "#193b35", "#8ce8bf"
        )
        self.btn_load_photo.pack(fill="x", padx=14, pady=4)

        self.btn_load_video = make_button(
            sidebar, "▣  Загрузить видео", self.load_video, "#18314c", "#9bcaff"
        )
        self.btn_load_video.pack(fill="x", padx=14, pady=4)

        tk.Frame(sidebar, bg=border, height=1).pack(fill="x", padx=18, pady=18)

        tk.Label(
            sidebar, text="УПРАВЛЕНИЕ ВИДЕО",
            font=("Segoe UI", 7, "bold"), bg="#0e1929", fg="#63758f"
        ).pack(anchor="w", padx=22, pady=(0, 10))

        self.btn_select_roi = make_button(
            sidebar, "⌖  Выбрать загон", self.select_pen
        )
        self.btn_select_roi.pack(fill="x", padx=14, pady=4)

        self.btn_start = make_button(
            sidebar, "▶  Старт", self.start_video, green, "#062016"
        )
        self.btn_start.pack(fill="x", padx=14, pady=4)

        self.btn_pause = make_button(
            sidebar, "Ⅱ  Пауза", self.toggle_pause
        )
        self.btn_pause.pack(fill="x", padx=14, pady=4)

        self.btn_stop = make_button(
            sidebar, "■  Стоп", self.stop_video, "#48242e", "#ff9da4"
        )
        self.btn_stop.pack(fill="x", padx=14, pady=4)

        tk.Frame(sidebar, bg=border, height=1).pack(fill="x", padx=18, pady=18)

        tk.Label(
            sidebar, text="МОДЕЛЬ И ДАННЫЕ",
            font=("Segoe UI", 7, "bold"), bg="#0e1929", fg="#63758f"
        ).pack(anchor="w", padx=22, pady=(0, 10))

        self.btn_evaluate = make_button(
            sidebar, "◫  Оценить модель", self.evaluate_model
        )
        self.btn_evaluate.pack(fill="x", padx=14, pady=4)

        self.btn_save_case = make_button(
            sidebar, "⚑  Сохранить случай", self.save_hard_case
        )
        self.btn_save_case.pack(fill="x", padx=14, pady=4)

        self.btn_train = make_button(
            sidebar, "⟳  Дообучить модель", self.train_improved_model
        )
        self.btn_train.pack(fill="x", padx=14, pady=4)

        model_card = tk.Frame(sidebar, bg=panel, highlightbackground=border, highlightthickness=1)
        model_card.pack(side="bottom", fill="x", padx=14, pady=18)

        tk.Label(
            model_card, text="АКТИВНАЯ МОДЕЛЬ",
            font=("Segoe UI", 7, "bold"), bg=panel, fg=muted
        ).pack(anchor="w", padx=12, pady=(11, 5))

        tk.Label(
            model_card, text=self.current_model_path.name,
            font=("Segoe UI", 9, "bold"), bg=panel, fg=text,
            wraplength=185, justify="left"
        ).pack(anchor="w", padx=12)

        self.model_path_label = tk.Label(
            model_card, text=str(self.current_model_path.parent),
            font=("Segoe UI", 7), bg=panel, fg=muted,
            wraplength=185, justify="left"
        )
        self.model_path_label.pack(anchor="w", padx=12, pady=(4, 11))

        content = tk.Frame(shell, bg=bg)
        content.pack(side="left", fill="both", expand=True, padx=25, pady=22)

        topbar = tk.Frame(content, bg=bg)
        topbar.pack(fill="x", pady=(0, 18))

        heading = tk.Frame(topbar, bg=bg)
        heading.pack(side="left", fill="x", expand=True)

        tk.Label(
            heading, text="Панель мониторинга",
            font=("Segoe UI", 21, "bold"), bg=bg, fg=text
        ).pack(anchor="w")

        tk.Label(
            heading, text="Детекция и отслеживание животных в реальном времени",
            font=("Segoe UI", 9), bg=bg, fg=muted
        ).pack(anchor="w", pady=(4, 0))

        self.status_badge = tk.Label(
            topbar, text="●  СИСТЕМА ГОТОВА",
            font=("Segoe UI", 8, "bold"), bg="#17372f", fg="#83e4b7",
            padx=13, pady=9
        )
        self.status_badge.pack(side="right", anchor="n")

        viewer_card = tk.Frame(
            content, bg=panel, highlightbackground=border, highlightthickness=1
        )
        viewer_card.pack(fill="both", expand=True)

        viewer_header = tk.Frame(viewer_card, bg=panel)
        viewer_header.pack(fill="x", padx=18, pady=(14, 12))

        tk.Label(
            viewer_header, text="ВИЗУАЛИЗАЦИЯ",
            font=("Segoe UI", 8, "bold"), bg=panel, fg=muted
        ).pack(side="left")

        tk.Label(
            viewer_header, text="LIVE VIEW",
            font=("Segoe UI", 7, "bold"), bg="#193b35", fg="#8ce8bf",
            padx=9, pady=4
        ).pack(side="right")

        self.image_frame = tk.Frame(viewer_card, bg="#070d16", width=980, height=520)
        self.image_frame.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.image_frame.pack_propagate(False)

        self.image_label = tk.Label(
            self.image_frame,
            bg="#070d16",
            text="Загрузите фотографию или видеозапись\n\nПоддерживаются JPG, PNG, MP4, AVI и другие форматы",
            font=("Segoe UI", 11),
            fg="#70839e",
            anchor="center",
            justify="center"
        )
        self.image_label.pack(fill="both", expand=True)

        self.image_label.bind("<ButtonPress-1>", self.on_roi_mouse_down)
        self.image_label.bind("<B1-Motion>", self.on_roi_mouse_move)
        self.image_label.bind("<ButtonRelease-1>", self.on_roi_mouse_up)

        status_card = tk.Frame(
            content, bg=panel, highlightbackground=border, highlightthickness=1
        )
        status_card.pack(fill="x", pady=(14, 0))

        status_header = tk.Frame(status_card, bg=panel)
        status_header.pack(fill="x", padx=16, pady=(12, 4))

        tk.Label(
            status_header, text="СОСТОЯНИЕ ОБРАБОТКИ",
            font=("Segoe UI", 8, "bold"), bg=panel, fg=muted
        ).pack(anchor="w")

        self.result_label = tk.Label(
            status_card, text="Ожидание данных",
            font=("Segoe UI", 11, "bold"), bg=panel, fg=green,
            anchor="w", justify="left"
        )
        self.result_label.pack(fill="x", padx=16, pady=(5, 3))

        self.info_label = tk.Label(
            status_card, text="Загрузите изображение или видео, чтобы начать работу",
            font=("Segoe UI", 8), bg=panel, fg=muted,
            anchor="w", justify="left", wraplength=1000
        )
        self.info_label.pack(fill="x", padx=16, pady=(0, 13))

        events_card = tk.Frame(
            content, bg=panel, highlightbackground=border, highlightthickness=1
        )
        events_card.pack(fill="x", pady=(14, 0))

        events_header = tk.Frame(events_card, bg=panel)
        events_header.pack(fill="x", padx=16, pady=(11, 7))

        tk.Label(
            events_header, text="ЖУРНАЛ СОБЫТИЙ",
            font=("Segoe UI", 8, "bold"), bg=panel, fg=muted
        ).pack(side="left")

        tk.Label(
            events_header, text="Последние 30 записей",
            font=("Segoe UI", 7), bg=panel, fg="#64758e"
        ).pack(side="right")

        event_body = tk.Frame(events_card, bg=panel)
        event_body.pack(fill="x", padx=14, pady=(0, 12))

        scrollbar = tk.Scrollbar(event_body, orient="vertical")
        self.event_listbox = tk.Listbox(
            event_body,
            height=4,
            font=("Segoe UI", 8),
            bg="#0d1726",
            fg="#c5d2e3",
            selectbackground="#214d46",
            selectforeground="#ffffff",
            activestyle="none",
            relief="flat",
            bd=0,
            highlightthickness=0,
            yscrollcommand=scrollbar.set
        )
        scrollbar.config(command=self.event_listbox.yview)
        self.event_listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def read_image_safe(self, file_path):

        """Чтение изображения, в том числе если в пути есть кириллица."""

        try:

            data = np.fromfile(file_path, dtype=np.uint8)

            img = cv2.imdecode(data, cv2.IMREAD_COLOR)

            if img is not None:

                return img

        except Exception as exc:

            print(f"[WARN] imdecode: {exc}")



        try:

            pil_img = Image.open(file_path).convert("RGB")

            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        except Exception as exc:

            print(f"[ERROR] Pillow: {exc}")

            return None



    def _display_frame(self, frame):

        """Показывает кадр в существующем окне с сохранением пропорций."""

        if frame is None:

            return



        frame_h, frame_w = frame.shape[:2]

        box_w = max(self.image_label.winfo_width(), 860)

        box_h = max(self.image_label.winfo_height(), 480)



        scale = min((box_w - 8) / frame_w, (box_h - 8) / frame_h)

        new_w = max(1, int(frame_w * scale))

        new_h = max(1, int(frame_h * scale))



        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(rgb)



        self.display_scale = scale

        self.display_offset_x = (box_w - new_w) // 2

        self.display_offset_y = (box_h - new_h) // 2



        photo = ImageTk.PhotoImage(pil_img)

        self.current_image_ref = photo

        self.image_label.config(image=photo, text="")

        self.image_label.image = photo



    def load_image(self):

        """Обработка фотографии — исходная функция сохранена."""

        if self.video_running:

            messagebox.showwarning("Видео обрабатывается", "Сначала остановите видео.")

            return



        file_path = filedialog.askopenfilename(

            title="Выберите изображение",

            filetypes=[

                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),

                ("Все файлы", "*.*")

            ]

        )

        if not file_path:

            return



        self.result_label.config(text="Обработка изображения...", fg="black")

        self.root.update_idletasks()



        img = self.read_image_safe(file_path)

        if img is None:

            messagebox.showerror(

                "Ошибка чтения",

                f"Не удалось прочитать файл:\n{os.path.basename(file_path)}"

            )

            return



        if self.model is None:

            messagebox.showerror("Ошибка модели", "Модель не загружена.")

            return



        try:

            results = self.model.predict(img, conf=CONFIDENCE, verbose=False)

            result = results[0]

            annotated = result.plot()

            count = len(result.boxes) if result.boxes is not None else 0



            self.current_raw_frame = img.copy()

            self.current_processed_frame = annotated.copy()

            self._display_frame(annotated)



            h, w = img.shape[:2]

            self.result_label.config(

                text=f"Обнаружено коров: {count}",

                fg="#2e7d32" if count else "#d32f2f"

            )

            self.info_label.config(text=f"Изображение: {w} × {h} px")

            print(f"[INFO] Обнаружено объектов: {count}")



        except Exception as exc:

            messagebox.showerror("Ошибка модели", f"Ошибка при детекции:\n{exc}")

            self.result_label.config(text="Ошибка модели", fg="#d32f2f")



    def load_video(self):

        """Выбор MP4 и показ первого кадра перед выбором области загона."""

        if self.video_running:

            messagebox.showwarning("Видео обрабатывается", "Сначала остановите текущее видео.")

            return



        path = filedialog.askopenfilename(

            title="Выберите видеозапись",

            filetypes=[

                ("Видео MP4", "*.mp4"),

                ("Все видео", "*.mp4 *.avi *.mov *.mkv"),

                ("Все файлы", "*.*")

            ]

        )

        if not path:

            return



        cap = cv2.VideoCapture(path)

        if not cap.isOpened():

            messagebox.showerror("Ошибка видео", "Не удалось открыть видеозапись.")

            return



        ok, frame = cap.read()

        cap.release()

        if not ok:

            messagebox.showerror("Ошибка видео", "Не удалось прочитать первый кадр.")

            return



        self.video_path = path

        self.roi = None

        self.selecting_roi = False

        self.current_raw_frame = frame.copy()

        self.current_processed_frame = frame.copy()

        self._display_frame(frame)



        cap_info = cv2.VideoCapture(path)

        fps = cap_info.get(cv2.CAP_PROP_FPS)

        count = cap_info.get(cv2.CAP_PROP_FRAME_COUNT)

        cap_info.release()

        duration = count / fps if fps else 0



        self.result_label.config(text="Видео загружено. Выберите загон или нажмите Старт.", fg="#2e7d32")

        self.info_label.config(

            text=f"{os.path.basename(path)} | {frame.shape[1]} × {frame.shape[0]} px | {duration:.1f} сек."

        )

        self._add_event("Видео загружено: " + os.path.basename(path))



    def select_pen(self):

        """Включает рисование прямоугольной области загона мышью."""

        if self.video_running:

            messagebox.showwarning("Видео обрабатывается", "Остановите видео перед выбором загона.")

            return

        if self.current_raw_frame is None or not self.video_path:

            messagebox.showinfo("Выбор загона", "Сначала загрузите видео.")

            return



        self.selecting_roi = True

        self.roi = None

        self.roi_start = None

        self.result_label.config(

            text="Обведите загон мышью: зажмите левую кнопку и протяните рамку.",

            fg="#b35c00"

        )

        self._display_frame(self.current_raw_frame)



    def _widget_to_frame(self, event):

        """Перевод координат мыши из окна Tkinter в координаты исходного кадра."""

        if self.current_raw_frame is None or self.display_scale <= 0:

            return None



        x = (event.x - self.display_offset_x) / self.display_scale

        y = (event.y - self.display_offset_y) / self.display_scale



        h, w = self.current_raw_frame.shape[:2]

        x = int(max(0, min(w - 1, x)))

        y = int(max(0, min(h - 1, y)))

        return x, y



    def on_roi_mouse_down(self, event):

        if not self.selecting_roi:

            return

        point = self._widget_to_frame(event)

        if point:

            self.roi_start = point



    def on_roi_mouse_move(self, event):

        if not self.selecting_roi or not self.roi_start:

            return

        point = self._widget_to_frame(event)

        if not point:

            return



        preview = self.current_raw_frame.copy()

        cv2.rectangle(preview, self.roi_start, point, (0, 0, 255), 3)

        self._display_frame(preview)



    def on_roi_mouse_up(self, event):

        if not self.selecting_roi or not self.roi_start:

            return

        point = self._widget_to_frame(event)

        if not point:

            self.selecting_roi = False

            return



        x1 = min(self.roi_start[0], point[0])

        y1 = min(self.roi_start[1], point[1])

        x2 = max(self.roi_start[0], point[0])

        y2 = max(self.roi_start[1], point[1])



        self.selecting_roi = False

        self.roi_start = None



        if (x2 - x1) < 10 or (y2 - y1) < 10:

            messagebox.showwarning("Область слишком мала", "Нарисуйте прямоугольник побольше.")

            self._display_frame(self.current_raw_frame)

            return



        self.roi = (x1, y1, x2, y2)

        preview = self.current_raw_frame.copy()

        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 3)

        cv2.putText(

            preview, "ЗАГОН", (x1 + 5, max(25, y1 - 8)),

            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2

        )

        self.current_processed_frame = preview.copy()

        self._display_frame(preview)

        self.result_label.config(text="Область загона выбрана", fg="#2e7d32")

        self.info_label.config(text=f"Координаты загона: {self.roi}")

        self._add_event(f"Выбрана область загона: {self.roi}")



    def start_video(self):

        if not self.video_path:

            messagebox.showinfo("Видео", "Сначала нажмите «Загрузить видео».")

            return

        if self.video_running:

            return

        if self.model is None:

            messagebox.showerror("Модель", "Обученная модель не загружена.")

            return



        if self.roi is None:

            proceed = messagebox.askyesno(

                "Область загона не выбрана",

                "Видео можно обработать без контроля выхода из загона.\n"

                "События выхода по ID регистрироваться не будут.\n\nПродолжить?"

            )

            if not proceed:

                return



        self.stop_event.clear()

        self.pause_event.set()

        self.video_running = True

        self.btn_pause.config(text="Пауза")

        self.result_label.config(text="Обработка видео...", fg="#1b65a8")

        self.info_label.config(text="Запуск детекции и отслеживания объектов...")

        self.event_records = []

        self.event_listbox.delete(0, tk.END)



        self.video_thread = threading.Thread(

            target=self._video_worker,

            args=(self.video_path, str(self.current_model_path), self.roi),

            daemon=True

        )

        self.video_thread.start()



    def _video_worker(self, video_path, model_path, roi):

        """Фоновая обработка видео; Tkinter из этого потока не вызывается."""

        cap = cv2.VideoCapture(video_path)

        writer = None

        output_path = None



        try:

            if not cap.isOpened():

                self.video_queue.put({"type": "error", "text": "Не удалось открыть видео."})

                return



            fps = cap.get(cv2.CAP_PROP_FPS)

            if not fps or fps <= 0:

                fps = 24.0



            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))



            VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            stem = Path(video_path).stem

            output_path = VIDEO_OUTPUT_DIR / f"{stem}_tracked.mp4"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

            if not writer.isOpened():

                writer = None

                self.video_queue.put({

                    "type": "message",

                    "text": "Не удалось создать MP4-файл результата; отображение видео продолжится."

                })



            video_model = YOLO(model_path)

            entered_roi = set()

            exited_ids = set()

            all_ids = set()

            frame_index = 0



            while not self.stop_event.is_set():

                if not self.pause_event.wait(timeout=0.1):

                    continue



                ok, frame = cap.read()

                if not ok:

                    break



                frame_index += 1

                results = video_model.track(

                    frame,

                    persist=True,

                    tracker=TRACKER_CONFIG,

                    conf=CONFIDENCE,

                    imgsz=640,

                    classes=[0],

                    verbose=False

                )

                result = results[0]

                boxes = result.boxes



                detections = 0

                active_ids = set()

                exit_events = []



                if boxes is not None and len(boxes) > 0:

                    xyxy = boxes.xyxy.cpu().numpy().astype(int)

                    cls_values = boxes.cls.cpu().numpy().astype(int)

                    conf_values = boxes.conf.cpu().numpy()

                    track_values = boxes.id

                    ids = track_values.cpu().numpy().astype(int) if track_values is not None else [None] * len(xyxy)



                    detections = len(xyxy)



                    for box, cls_id, confidence, track_id in zip(xyxy, cls_values, conf_values, ids):

                        x1, y1, x2, y2 = [int(v) for v in box]

                        if track_id is not None:

                            track_id = int(track_id)

                            active_ids.add(track_id)

                            all_ids.add(track_id)



                                                                                                     

                        center_x = int((x1 + x2) / 2)

                        foot_y = int(y2)



                        if roi is not None and track_id is not None:

                            rx1, ry1, rx2, ry2 = roi

                            inside = rx1 <= center_x <= rx2 and ry1 <= foot_y <= ry2



                            if inside:

                                entered_roi.add(track_id)

                            elif track_id in entered_roi and track_id not in exited_ids:

                                exited_ids.add(track_id)

                                seconds = frame_index / fps

                                event = {

                                    "cow_id": track_id,

                                    "seconds": seconds,

                                    "time": self._format_time(seconds),

                                    "frame": frame_index,

                                    "video": os.path.basename(video_path)

                                }

                                exit_events.append(event)



                                                                     

                        color = (0, 220, 0)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                        label = f"ID {track_id}" if track_id is not None else "cow"

                        label += f" {confidence:.2f}"

                        cv2.putText(

                            frame, label, (x1, max(20, y1 - 7)),

                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2

                        )



                if roi is not None:

                    rx1, ry1, rx2, ry2 = roi

                    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 3)

                    cv2.putText(

                        frame, "ЗАГОН", (rx1 + 5, max(25, ry1 - 8)),

                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2

                    )



                cv2.putText(

                    frame,

                    f"Detected: {detections} | IDs: {len(active_ids)} | Exited: {len(exited_ids)}",

                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2

                )



                if writer is not None:

                    writer.write(frame)



                self.video_queue.put({

                    "type": "frame",

                    "frame": frame,

                    "detections": detections,

                    "active_ids": len(active_ids),

                    "total_ids": len(all_ids),

                    "exited": len(exited_ids),

                    "frame_index": frame_index,

                    "fps": fps,

                    "events": exit_events

                })



            self.video_queue.put({

                "type": "done",

                "output_path": str(output_path) if writer is not None else None,

                "total_ids": len(all_ids),

                "exited": len(exited_ids)

            })



        except Exception as exc:

            self.video_queue.put({"type": "error", "text": f"Ошибка обработки видео: {exc}"})

        finally:

            cap.release()

            if writer is not None:

                writer.release()



    @staticmethod

    def _format_time(seconds):

        minutes = int(seconds // 60)

        secs = seconds % 60

        return f"{minutes:02d}:{secs:05.2f}"



    def toggle_pause(self):

        if not self.video_running:

            return

        if self.pause_event.is_set():

            self.pause_event.clear()

            self.btn_pause.config(text="Продолжить")

            self.result_label.config(text="Видео на паузе", fg="#b35c00")

        else:

            self.pause_event.set()

            self.btn_pause.config(text="Пауза")

            self.result_label.config(text="Обработка видео...", fg="#1b65a8")



    def stop_video(self):

        if not self.video_running:

            return

        self.stop_event.set()

        self.pause_event.set()

        self.result_label.config(text="Остановка видео...", fg="#b35c00")



    def poll_video_queue(self):

        """Получает кадры и события из фонового потока и обновляет интерфейс."""

        try:

            while True:

                item = self.video_queue.get_nowait()

                item_type = item.get("type")



                if item_type == "frame":

                    frame = item["frame"]

                    self.current_raw_frame = frame.copy()

                    self.current_processed_frame = frame.copy()

                    self._display_frame(frame)



                    self.result_label.config(

                        text=(

                            f"Обнаружено сейчас: {item['detections']} | "

                            f"Отслеживается ID: {item['active_ids']} | "

                            f"Всего ID: {item['total_ids']} | "

                            f"Покинули загон: {item['exited']}"

                        ),

                        fg="#2e7d32"

                    )

                    self.info_label.config(

                        text=f"Кадр: {item['frame_index']} | FPS исходного видео: {item['fps']:.1f}"

                    )



                    for event in item.get("events", []):

                        self._register_exit_event(event)



                elif item_type == "done":

                    self.video_running = False

                    self.btn_pause.config(text="Пауза")

                    output = item.get("output_path")

                    text = (

                        f"Обработка завершена. Уникальных ID: {item['total_ids']}; "

                        f"выходов: {item['exited']}."

                    )

                    if output:

                        text += f" Видео сохранено: {output}"

                    self.result_label.config(text="Обработка видео завершена", fg="#2e7d32")

                    self.info_label.config(text=text)

                    if output:

                        self._add_event("Результат сохранён: " + output)



                elif item_type == "error":

                    self.video_running = False

                    self.result_label.config(text="Ошибка обработки видео", fg="#d32f2f")

                    messagebox.showerror("Ошибка", item.get("text", "Неизвестная ошибка"))



                elif item_type == "message":

                    self._add_event(item.get("text", ""))



                elif item_type == "evaluation_done":

                    self.busy_task = False

                    m = item["metrics"]

                    text = (

                        f"Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | "

                        f"mAP50: {m['map50']:.4f} | mAP50-95: {m['map']:.4f}"

                    )

                    self.result_label.config(text="Оценка модели завершена", fg="#2e7d32")

                    self.info_label.config(text=text)

                    messagebox.showinfo("Метрики модели", text)



                elif item_type == "task_error":

                    self.busy_task = False

                    self.result_label.config(text="Операция завершилась с ошибкой", fg="#d32f2f")

                    messagebox.showerror("Ошибка", item.get("text", "Неизвестная ошибка"))



                elif item_type == "training_done":

                    self.busy_task = False

                    new_path = Path(item["model_path"])

                    if new_path.exists():

                        self.current_model_path = new_path

                        self.model = YOLO(str(new_path))

                        self.result_label.config(text="Новая версия модели загружена", fg="#2e7d32")

                        self.info_label.config(text=f"Активная модель: {new_path}")

                        messagebox.showinfo(

                            "Дообучение завершено",

                            "Новая модель сохранена отдельно и загружена в программу:\n"

                            f"{new_path}\n\nИсходный best.pt не изменён."

                        )

                    else:

                        self.result_label.config(text="Модель обучена, но best.pt не найден", fg="#b35c00")

                        self.info_label.config(text=str(new_path))



        except queue.Empty:

            pass



        self.root.after(50, self.poll_video_queue)



    def _register_exit_event(self, event):

        cow_id = event["cow_id"]

        text = f"Корова ID {cow_id} покинула загон — {event['time']}"

        self._add_event(text)

        self.event_records.append(event)



        file_exists = EVENTS_FILE.exists()

        try:

            with open(EVENTS_FILE, "a", newline="", encoding="utf-8-sig") as file:

                writer = csv.DictWriter(

                    file,

                    fieldnames=["video", "cow_id", "time", "seconds", "frame"]

                )

                if not file_exists:

                    writer.writeheader()

                writer.writerow({

                    "video": event["video"],

                    "cow_id": cow_id,

                    "time": event["time"],

                    "seconds": event["seconds"],

                    "frame": event["frame"]

                })

        except Exception as exc:

            print(f"[WARN] Не удалось записать журнал событий: {exc}")



    def _add_event(self, text):

        if not hasattr(self, "event_listbox"):

            return

        self.event_listbox.insert(tk.END, text)

        while self.event_listbox.size() > 30:

            self.event_listbox.delete(0)

        self.event_listbox.yview_moveto(1)



    def save_hard_case(self):

        """Сохраняет текущий сложный кадр и описание причины."""

        frame = self.current_processed_frame

        if frame is None:

            messagebox.showinfo("Сложный случай", "Сначала загрузите фото или видео.")

            return



        categories = (

            "Перекрытие коров; Плохое освещение; Корова видна частично; "

            "Животное далеко; Ложное обнаружение; Другая ошибка"

        )

        category = simpledialog.askstring(

            "Категория сложного случая",

            "Укажите категорию:\n" + categories,

            parent=self.root

        )

        if not category:

            return



        HARD_CASES_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        image_path = HARD_CASES_DIR / f"case_{timestamp}.jpg"

        metadata_path = HARD_CASES_DIR / f"case_{timestamp}.json"



        try:

            ok, encoded = cv2.imencode(".jpg", frame)

            if not ok:

                raise RuntimeError("Не удалось закодировать изображение.")

            encoded.tofile(str(image_path))



            metadata = {

                "category": category.strip(),

                "image": image_path.name,

                "video": os.path.basename(self.video_path) if self.video_path else None,

                "created_at": datetime.now().isoformat(timespec="seconds"),

                "model": str(self.current_model_path)

            }

            metadata_path.write_text(

                json.dumps(metadata, ensure_ascii=False, indent=2),

                encoding="utf-8"

            )

            messagebox.showinfo(

                "Сохранено",

                f"Сложный случай сохранён:\n{image_path}"

            )

        except Exception as exc:

            messagebox.showerror("Ошибка сохранения", str(exc))



    def _prepare_data_yaml(self):

        """Создаёт временный YAML с абсолютным путём к dataset."""

        if not DATA_YAML.exists():

            raise FileNotFoundError(f"Не найден файл: {DATA_YAML}")



        config = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))

        data_root = Path(config.get("path", "./dataset"))

        if not data_root.is_absolute():

            data_root = (DATA_YAML.parent / data_root).resolve()



        if not data_root.exists():

            raise FileNotFoundError(f"Не найдена папка датасета: {data_root}")



        config["path"] = str(data_root)

        runtime_yaml = BASE_DIR / "_runtime_data.yaml"

        runtime_yaml.write_text(

            yaml.safe_dump(config, allow_unicode=True, sort_keys=False),

            encoding="utf-8"

        )

        return runtime_yaml



    def evaluate_model(self):

        """Оценка текущей модели на test/images из data.yaml."""

        if self.video_running or self.busy_task:

            messagebox.showwarning("Занято", "Дождитесь завершения текущей операции.")

            return



        if not DATA_YAML.exists():

            messagebox.showerror("Датасет", f"Не найден data.yaml:\n{DATA_YAML}")

            return



        self.busy_task = True

        self.result_label.config(text="Оценка модели на тестовой выборке...", fg="#1b65a8")

        threading.Thread(target=self._evaluate_worker, daemon=True).start()



    def _evaluate_worker(self):

        try:

            runtime_yaml = self._prepare_data_yaml()

            eval_model = YOLO(str(self.current_model_path))

            metrics = eval_model.val(

                data=str(runtime_yaml),

                split="test",

                imgsz=640,

                plots=True,

                verbose=False,

                workers=0,

                project=str(BASE_DIR / "runs" / "evaluation"),

                name="test_metrics",

                exist_ok=True

            )



            box = metrics.box

            values = {

                "precision": float(box.mp),

                "recall": float(box.mr),

                "map50": float(box.map50),

                "map": float(box.map)

            }



            file_exists = METRICS_FILE.exists()

            with open(METRICS_FILE, "a", newline="", encoding="utf-8-sig") as file:

                writer = csv.DictWriter(

                    file,

                    fieldnames=["date", "model", "precision", "recall", "map50", "map50_95"]

                )

                if not file_exists:

                    writer.writeheader()

                writer.writerow({

                    "date": datetime.now().isoformat(timespec="seconds"),

                    "model": str(self.current_model_path),

                    "precision": values["precision"],

                    "recall": values["recall"],

                    "map50": values["map50"],

                    "map50_95": values["map"]

                })



            self.video_queue.put({"type": "evaluation_done", "metrics": values})

        except Exception as exc:

            self.video_queue.put({"type": "task_error", "text": f"Не удалось оценить модель: {exc}"})



    def train_improved_model(self):

        """Дообучение в отдельной папке, исходные веса остаются нетронутыми."""

        if self.video_running or self.busy_task:

            messagebox.showwarning("Занято", "Дождитесь завершения текущей операции.")

            return



        if not DATA_YAML.exists() or not DATASET_DIR.exists():

            messagebox.showerror(

                "Датасет не найден",

                "Для дообучения нужны data.yaml и папка dataset с train/val изображениями."

            )

            return



        answer = messagebox.askyesno(

            "Дообучение модели",

            "Будет создана отдельная версия модели на основе текущего best.pt.\n"

            "Исходные веса не будут перезаписаны.\n\n"

            "Обучение может занять продолжительное время.\n\nПродолжить?"

        )

        if not answer:

            return



        self.busy_task = True

        self.result_label.config(text="Подготовка дообучения модели...", fg="#1b65a8")

        threading.Thread(target=self._training_worker, daemon=True).start()



    def _training_worker(self):

        try:

            runtime_yaml = self._prepare_data_yaml()

            training_model = YOLO(str(self.current_model_path))

            training_model.train(

                data=str(runtime_yaml),

                epochs=30,

                imgsz=640,

                batch=4,

                patience=10,

                workers=0,

                plots=True,

                project=str(BASE_DIR / "runs" / "detect"),

                name="cow_project_improved",

                exist_ok=True

            )



            improved_path = (

                BASE_DIR / "runs" / "detect" / "cow_project_improved" /

                "weights" / "best.pt"

            )

            if not improved_path.exists():

                raise FileNotFoundError(

                    "Обучение завершилось, но файл best.pt не найден:\n"

                    f"{improved_path}"

                )



            self.video_queue.put({

                "type": "training_done",

                "model_path": str(improved_path)

            })

        except Exception as exc:

            self.video_queue.put({"type": "task_error", "text": f"Ошибка дообучения: {exc}"})



    def on_close(self):

        if self.video_running:

            self.stop_event.set()

            self.pause_event.set()

        self.root.destroy()





if __name__ == "__main__":

    root = tk.Tk()

    app = CowDetectorApp(root)

    root.mainloop()
