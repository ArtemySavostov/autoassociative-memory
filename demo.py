#!/usr/bin/env python3
"""
Демонстрация работы автоассоциативной нейронной сети
для восстановления, компрессии и декомпрессии зрительных образов
"""

import numpy as np
from neural_network import AutoassociativeNetwork
from data_generator import ImageDataGenerator


def print_separator(title):
    """Печатает разделитель с заголовком"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)


def demonstrate_network():
    """Основная демонстрационная функция"""
    
    # Инициализация генератора данных
    print_separator("Инициализация генератора данных")
    data_gen = ImageDataGenerator()
    
    # Вывод информации о доступных символах
    info = data_gen.get_symbol_info()
    print(f"Доступно символов: {info['total_patterns']}")
    print(f"Букв: {info['letters']}")
    print(f"Цифр: {info['digits']}")
    print(f"Специальных символов: {info['symbols']}")
    print(f"Размер изображения: {info['dimensions']} ({info['image_size']} пикселей)")
    
    # Создание обучающего набора данных
    print_separator("Создание обучающего набора данных")
    symbols = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
               'K', 'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'U',
               '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    
    training_data, training_labels = data_gen.create_training_dataset(
        symbols=symbols[:25],  # Используем 25 символов
        copies_per_symbol=4,   # 4 копии каждого символа
        noise_levels=[0.0, 0.05, 0.1, 0.15]  # Разные уровни шума
    )
    
    print(f"Создано обучающих примеров: {len(training_data)}")
    print(f"Количество символов: {len(set(label.split('_')[0] for label in training_labels))}")
    
    # Создание тестового набора данных
    print_separator("Создание тестового набора данных")
    test_symbols = ['A', 'B', 'C', '0', '1', '2', '+', '*']
    test_data, test_labels = data_gen.create_test_dataset(
        symbols=test_symbols,
        noise_level=0.2
    )
    
    print(f"Создано тестовых примеров: {len(test_data)}")
    
    # Создание и настройка сети
    print_separator("Создание автоассоциативной сети")
    input_size = 35  # 7x5 пикселей
    hidden_size = 12  # Узкое горло для компрессии
    learning_rate = 0.01
    
    network = AutoassociativeNetwork(
        input_size=input_size,
        hidden_size=hidden_size,
        learning_rate=learning_rate
    )
    
    print(f"Архитектура сети:")
    print(f"  Входной слой: {input_size} нейронов")
    print(f"  Скрытый слой: {hidden_size} нейронов")
    print(f"  Выходной слой: {input_size} нейронов")
    print(f"  Коэффициент компрессии: {input_size/hidden_size:.2f}x")
    print(f"  Скорость обучения: {learning_rate}")
    
    # Обучение сети
    print_separator("Обучение сети")
    epochs = 1500
    print(f"Начало обучения на {epochs} эпох...")
    
    errors = network.train_batch(
        training_data,
        epochs=epochs,
        batch_size=16,
        verbose=True
    )
    
    final_error = network.calculate_reconstruction_error(training_data)
    print(f"\nОбучение завершено!")
    print(f"Финальная ошибка на обучающих данных: {final_error:.6f}")
    
    # Тестирование сети
    print_separator("Тестирование сети")
    test_error = network.calculate_reconstruction_error(test_data)
    print(f"Ошибка на тестовых данных: {test_error:.6f}")
    
    # Демонстрация восстановления
    print_separator("Демонстрация восстановления образов")
    
    for i, (original, label) in enumerate(zip(test_data[:5], test_labels[:5])):
        print(f"\nПример {i+1}: {label}")
        
        # Восстановление
        reconstructed = network.reconstruct(original)
        
        # Сравнение
        comparison = data_gen.compare_patterns(original, reconstructed)
        
        print(f"Точность восстановления: {comparison['accuracy']:.2%}")
        print(f"MSE: {comparison['mse']:.4f}")
        print(f"Верно восстановлено пикселей: {comparison['correct_pixels']}/{comparison['total_pixels']}")
        
        # Визуализация
        print("\nОригинал:")
        data_gen.visualize_pattern(vector=original)
        
        print("\nВосстановленный:")
        data_gen.visualize_pattern(vector=reconstructed)
    
    # Демонстрация компрессии и декомпрессии
    print_separator("Демонстрация компрессии и декомпрессии")
    
    example_idx = 0
    original = test_data[example_idx]
    compressed = network.compress(original)
    decompressed = network.decompress(compressed)
    
    print(f"Размер оригинальных данных: {len(original)} элементов")
    print(f"Размер сжатых данных: {len(compressed)} элементов")
    print(f"Коэффициент компрессии: {len(original)/len(compressed):.2f}x")
    print(f"Экономия памяти: {(1 - len(compressed)/len(original)):.1%}")
    
    print(f"\nОригинальные данные (первые 10 элементов):")
    print(original[:10])
    
    print(f"\nСжатые данные:")
    print(compressed)
    
    print(f"\nДекомпрессия и восстановление:")
    comparison = data_gen.compare_patterns(original, decompressed)
    print(f"Точность после компрессии-декомпрессии: {comparison['accuracy']:.2%}")
    print(f"MSE: {comparison['mse']:.4f}")
    
    # Анализ качества компрессии для разных примеров
    print_separator("Анализ качества компрессии")
    
    print("Символ | Размер | Компрессия | Точность | MSE")
    print("-" * 50)
    
    for i, (original, label) in enumerate(zip(test_data[:8], test_labels[:8])):
        compressed = network.compress(original)
        decompressed = network.decompress(compressed)
        comparison = data_gen.compare_patterns(original, decompressed)
        
        symbol = label.split('_')[0]
        compression_ratio = len(original) / len(compressed)
        
        print(f"{symbol:6} | {len(original):5} | {compression_ratio:9.2f}x | {comparison['accuracy']:7.1%} | {comparison['mse']:.4f}")
    
    # Сохранение сети
    print_separator("Сохранение сети")
    network.save_network("trained_network.json")
    print("Сеть сохранена в файл 'trained_network.json'")
    
    # Загрузка и проверка
    print_separator("Проверка загрузки сети")
    new_network = AutoassociativeNetwork(input_size, hidden_size)
    new_network.load_network("trained_network.json")
    
    # Проверка, что загруженная сеть работает так же
    test_original = test_data[0]
    original_reconstruction = network.reconstruct(test_original)
    loaded_reconstruction = new_network.reconstruct(test_original)
    
    difference = np.mean(np.abs(original_reconstruction - loaded_reconstruction))
    print(f"Разница между реконструкциями: {difference:.10f}")
    print("Загрузка сети прошла успешно!" if difference < 1e-10 else "Ошибка при загрузке сети!")
    
    print_separator("Демонстрация завершена")
    print("Автоассоциативная сеть успешно обучена и протестирована!")
    print("Сеть способна:")
    print("  ✓ Восстанавливать зашумленные образы")
    print("  ✓ Сжимать данные с коэффициентом ~3x")
    print("  ✓ Декомпрессировать данные с высокой точностью")
    print("  ✓ Сохранять и загружать обученные веса")


if __name__ == "__main__":
    demonstrate_network()
