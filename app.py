from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
import cv2
import os
import logging
from datetime import datetime
import threading
import tempfile
from werkzeug.utils import secure_filename
import json
import uuid
import time

# Попробуем импортировать YOLO
try:
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("YOLO не установлен. Установите: pip install ultralytics")

# Настройка Flask
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PROCESSED_FOLDER'] = 'processed'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Создание папок
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Глобальный словарь для отслеживания задач
tasks = {}
tasks_lock = threading.Lock()  # Блокировка для потокобезопасности


# Инициализация YOLO
def initialize_yolo():
    """Инициализация YOLO модели"""
    if YOLO_AVAILABLE:
        try:
            model = YOLO('yolov8n.pt')  # nano модель (самая быстрая)
            logging.info("YOLO модель успешно загружена")
            return model
        except Exception as e:
            logging.error(f"Ошибка загрузки YOLO: {e}")
            return None
    return None


# Загружаем модель при старте
yolo_model = initialize_yolo()


def detect_person_yolo(frame, min_size=0.1):
    """Детекция человека с помощью YOLO на CPU"""
    if yolo_model is None:
        return False, 0.0

    try:
        # Изменяем размер для более быстрой обработки на CPU
        height, width = frame.shape[:2]

        # Для CPU используем меньший размер для скорости
        if max(width, height) > 640:
            resize_scale = 640 / max(width, height)
            new_width = int(width * resize_scale)
            new_height = int(height * resize_scale)
            resized_frame = cv2.resize(frame, (new_width, new_height))
        else:
            resized_frame = frame
            new_width, new_height = width, height

        # Детекция на CPU
        results = yolo_model(resized_frame, verbose=False, device='cpu')

        person_detected = False
        max_confidence = 0.0

        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    # Класс 0 в YOLO - это человек
                    if int(box.cls) == 0:
                        confidence = float(box.conf)

                        # Нормализованный размер относительно кадра
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        person_width = (x2 - x1) / new_width
                        person_height = (y2 - y1) / new_height
                        person_size = max(person_width, person_height)

                        if confidence > max_confidence:
                            max_confidence = confidence

                        if person_size > min_size and confidence > 0.3:
                            person_detected = True

        logging.info(f"YOLO CPU: уверенность {max_confidence:.2f}")
        return person_detected, max_confidence

    except Exception as e:
        logging.error(f"Ошибка YOLO детекции: {e}")
        return False, 0.0


def create_task():
    """Создание новой задачи с уникальным ID"""
    task_id = str(uuid.uuid4())
    with tasks_lock:
        tasks[task_id] = {
            'id': task_id,
            'status': 'created',
            'progress': 0,
            'processed_frames': 0,
            'total_frames': 0,
            'filename': '',
            'created_at': time.time(),
            'result': None,
            'error': None
        }
    return task_id


def update_task(task_id, **kwargs):
    """Обновление данных задачи"""
    with tasks_lock:
        if task_id in tasks:
            tasks[task_id].update(kwargs)


def get_task(task_id):
    """Получение задачи по ID"""
    with tasks_lock:
        return tasks.get(task_id, None)


def filter_video(input_video, threshold=0.5, min_size=0.1, task_id=None):
    """Основная функция фильтрации видео"""

    if yolo_model is None:
        raise Exception("YOLO модель не загружена")

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise Exception(f"Не удалось открыть видео файл: {input_video}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    logging.info(f"Параметры видео: {frame_width}x{frame_height}, FPS: {fps}")

    if fps <= 0:
        fps = 25  # Значение по умолчанию
        logging.warning(f"FPS не определен, установлено значение по умолчанию: {fps}")

    # Создание имени выходного файла
    base_name = os.path.basename(input_video)
    name, ext = os.path.splitext(base_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"filtered_{name}_{timestamp}.mp4"  # Всегда используем .mp4
    output_path = os.path.join(app.config['PROCESSED_FOLDER'], output_filename)

    # Используем кодек, который лучше поддерживается браузерами
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264 кодек
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    if not out.isOpened():
        # Пробуем другой кодек если первый не работает
        logging.warning("Кодек avc1 не поддерживается, пробуем mp4v")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        if not out.isOpened():
            raise Exception("Не удалось создать VideoWriter")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0
    removed_frames = 0
    removed_segments = []

    logging.info(f"Начало обработки видео: {input_video}")
    logging.info(f"Общее количество кадров: {total_frames}")

    if task_id:
        update_task(task_id,
                    status='processing',
                    total_frames=total_frames,
                    filename=base_name)

    segment_start = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logging.info("Достигнут конец видео.")
                break

            person_detected, confidence = detect_person_yolo(frame, min_size=min_size)

            # Сохраняем кадры БЕЗ человека
            if not person_detected or confidence < threshold:
                if segment_start is not None:
                    removed_segments.append((segment_start / fps, (frame_count - 1) / fps))
                    segment_start = None
                out.write(frame)
            else:
                removed_frames += 1
                if segment_start is None:
                    segment_start = frame_count

            frame_count += 1

            # Обновление прогресса
            if task_id:
                percent = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                update_task(task_id,
                            processed_frames=frame_count,
                            progress=percent)

            # Периодическое логирование для длинных видео
            if frame_count % 100 == 0:
                logging.info(f"Обработано {frame_count}/{total_frames} кадров")

        if segment_start is not None:
            removed_segments.append((segment_start / fps, (frame_count - 1) / fps))

    except Exception as e:
        logging.error(f"Ошибка во время обработки видео: {e}")
        if task_id:
            update_task(task_id, status='error', error=str(e))
        raise
    finally:
        cap.release()
        out.release()

    # Проверяем что файл создан и не пустой
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path)
        logging.info(f"Обработка завершена. Создан файл: {output_path} ({file_size} байт)")

        if file_size == 0:
            logging.error("Выходной файл пустой!")
            raise Exception("Выходной файл пустой")
    else:
        logging.error("Выходной файл не создан!")
        raise Exception("Выходной файл не создан")

    logging.info(f"Удалено кадров: {removed_frames}")

    result_data = {
        'output_path': output_path,
        'output_filename': output_filename,
        'removed_frames': removed_frames,
        'removed_segments': removed_segments,
        'total_frames': total_frames,
        'kept_frames': total_frames - removed_frames
    }

    if task_id:
        update_task(task_id, status='completed', result=result_data)

    return result_data


def allowed_file(filename):
    """Проверка расширения файла"""
    allowed_extensions = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


@app.route('/uploads/<path:filename>')
def serve_uploaded_file(filename):
    """Статическая раздача загруженных файлов"""
    try:
        logging.info(f"Запрос загруженного файла: {filename}")
        return send_from_directory(app.config['UPLOAD_FOLDER'], filename)
    except Exception as e:
        logging.error(f"Ошибка отдачи загруженного файла: {e}")
        return jsonify({'error': f'Файл не найден: {str(e)}'}), 404


@app.route('/processed/<path:filename>')
def serve_processed_file(filename):
    """Статическая раздача обработанных файлов"""
    try:
        logging.info(f"Запрос обработанного файла: {filename}")
        return send_from_directory(app.config['PROCESSED_FOLDER'], filename)
    except Exception as e:
        logging.error(f"Ошибка отдачи обработанного файла: {e}")
        return jsonify({'error': f'Файл не найден: {str(e)}'}), 404


# Маршруты Flask
@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html', yolo_available=YOLO_AVAILABLE)


@app.route('/upload', methods=['POST'])
def upload_video():
    """Загрузка и обработка видео"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'Файл не выбран'}), 400

        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'Файл не выбран'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Неподдерживаемый формат файла'}), 400

        # Получение параметров
        threshold = float(request.form.get('threshold', 0.5))
        min_size = float(request.form.get('min_size', 0.1))

        if not (0.1 <= threshold <= 1.0):
            return jsonify({'error': 'Порог должен быть между 0.1 и 1.0'}), 400
        if not (0.01 <= min_size <= 0.5):
            return jsonify({'error': 'Минимальный размер должен быть между 0.01 и 0.5'}), 400

        # Сохранение файла
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)

        logging.info(f"Файл сохранен: {input_path}")

        # Создание задачи
        task_id = create_task()

        # Запуск обработки в отдельном потоке
        def process_task():
            try:
                result = filter_video(input_path, threshold, min_size, task_id)
                logging.info(f"Задача {task_id} завершена успешно")
            except Exception as e:
                update_task(task_id, status='error', error=str(e))
                logging.error(f"Ошибка обработки задачи {task_id}: {e}")

        thread = threading.Thread(target=process_task)
        thread.daemon = True
        thread.start()

        return jsonify({
            'task_id': task_id,
            'message': 'Обработка начата',
            'filename': filename
        })

    except Exception as e:
        logging.error(f"Ошибка загрузки: {e}")
        return jsonify({'error': f'Ошибка загрузки: {str(e)}'}), 500


@app.route('/progress/<task_id>')
def get_progress(task_id):
    """Получение прогресса обработки"""
    task = get_task(task_id)
    if task:
        return jsonify({
            'progress': task.get('progress', 0),
            'status': task.get('status', 'unknown'),
            'processed': task.get('processed_frames', 0),
            'total': task.get('total_frames', 0),
            'filename': task.get('filename', ''),
            'error': task.get('error', '')
        })
    else:
        return jsonify({'error': 'Задача не найдена'}), 404


@app.route('/download/<task_id>')
def download_result(task_id):
    """Скачивание результата"""
    task = get_task(task_id)
    if task and task.get('status') == 'completed' and task.get('result'):
        result = task['result']
        output_path = result['output_path']

        if os.path.exists(output_path):
            return send_file(
                output_path,
                as_attachment=True,
                download_name=result['output_filename']
            )

    return jsonify({'error': 'Файл не найден'}), 404


@app.route('/results/<task_id>')
def get_results(task_id):
    """Получение результатов обработки"""
    task = get_task(task_id)
    if not task:
        return jsonify({'error': 'Задача не найдена'}), 404

    if task.get('status') == 'completed' and task.get('result'):
        result = task['result']
        return jsonify({
            'output_filename': result['output_filename'],
            'total_frames': result['total_frames'],
            'kept_frames': result['kept_frames'],
            'removed_frames': result['removed_frames'],
            'removed_segments': result['removed_segments'],
            'status': 'completed'
        })
    elif task.get('status') == 'error':
        return jsonify({
            'status': 'error',
            'error': task.get('error', 'Unknown error')
        })
    else:
        return jsonify({
            'status': task.get('status', 'unknown'),
            'progress': task.get('progress', 0)
        })


@app.route('/cleanup', methods=['POST'])
def cleanup_files():
    """Очистка временных файлов"""
    try:
        data = request.json
        task_id = data.get('task_id')

        if task_id:
            task = get_task(task_id)
            if task:
                filename = task.get('filename', '')

                # Удаляем загруженные файлы
                if filename:
                    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    if os.path.exists(upload_path):
                        os.remove(upload_path)
                        logging.info(f"Удален загруженный файл: {upload_path}")

                # Удаляем обработанные файлы
                if task.get('result'):
                    result_path = task['result']['output_path']
                    if os.path.exists(result_path):
                        os.remove(result_path)
                        logging.info(f"Удален обработанный файл: {result_path}")

                # Удаляем задачу из памяти
                with tasks_lock:
                    if task_id in tasks:
                        del tasks[task_id]

        return jsonify({'success': True, 'message': 'Файлы очищены'})
    except Exception as e:
        logging.error(f"Ошибка очистки: {e}")
        return jsonify({'error': f'Ошибка очистки: {str(e)}'}), 500


# Очистка старых задач (старше 1 часа)
def cleanup_old_tasks():
    """Очистка старых задач"""
    current_time = time.time()
    with tasks_lock:
        tasks_to_remove = []
        for task_id, task in tasks.items():
            if current_time - task.get('created_at', 0) > 3600:  # 1 час
                tasks_to_remove.append(task_id)

        for task_id in tasks_to_remove:
            del tasks[task_id]
            logging.info(f"Удалена старая задача: {task_id}")


if __name__ == '__main__':
    # Проверяем доступность YOLO
    if yolo_model is None and YOLO_AVAILABLE:
        logging.warning("YOLO модель не загружена. Функция фильтрации будет недоступна.")
    elif not YOLO_AVAILABLE:
        logging.warning("YOLO не установлен. Установите: pip install ultralytics")
    else:
        logging.info("YOLO модель успешно загружена и готова к работе")

    app.run(debug=True, host='0.0.0.0', port=5000)