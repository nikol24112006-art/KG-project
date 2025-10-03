#!/usr/bin/env python3
"""
Запуск веб-сервера для Video Person Filter
"""

from app import app
import os


def print_banner():
    """Печать информационного баннера"""
    print("=" * 60)
    print("Video Person Filter - Веб-приложение")
    print("=" * 60)
    print("Детекция человека с помощью YOLO на CPU")
    print("Режим работы: Только CPU")
    print("Папка загрузок: uploads/")
    print("Папка результатов: processed/")
    print("=" * 60)
    print("Сервер запущен: http://localhost:5000")
    print("Для остановки нажмите Ctrl+C")
    print("=" * 60)


def main():
    """Основная функция запуска"""
    # Создаем папки если их нет
    os.makedirs('.venv/uploads', exist_ok=True)
    os.makedirs('.venv/processed', exist_ok=True)
    os.makedirs('templates', exist_ok=True)

    # Печатаем баннер
    print_banner()

    # Запускаем сервер
    try:
        app.run(
            debug=True,
            host='0.0.0.0',  # Доступ с других устройств в сети
            port=5000,
            threaded=True  # Многопоточность для обработки нескольких запросов
        )
    except KeyboardInterrupt:
        print("\nСервер остановлен")
    except Exception as e:
        print(f"Ошибка запуска сервера: {e}")


if __name__ == '__main__':
    main()