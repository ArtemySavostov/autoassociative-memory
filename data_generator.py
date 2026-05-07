import numpy as np
import random
from typing import List, Tuple, Dict


class ImageDataGenerator:
    """
    Генератор наборов данных зрительных образов для обучения автоассоциативной сети
    """
    
    def __init__(self, image_height: int = 7, image_width: int = 5):
        """
        Инициализация генератора
        
        Args:
            image_height: Высота изображения
            image_width: Ширина изображения
        """
        self.height = image_height
        self.width = image_width
        self.image_size = image_height * image_width
        
        # Базовые паттерны символов (7x5)
        self.patterns = {
            # Буквы
            'A': [
                "01110",
                "10001", 
                "10001",
                "11111",
                "10001",
                "10001",
                "10001"
            ],
            'B': [
                "11110",
                "10001",
                "10001", 
                "11110",
                "10001",
                "10001",
                "11110"
            ],
            'C': [
                "01111",
                "10000",
                "10000",
                "10000",
                "10000", 
                "10000",
                "01111"
            ],
            'D': [
                "11110",
                "10001",
                "10001",
                "10001",
                "10001",
                "10001", 
                "11110"
            ],
            'E': [
                "11111",
                "10000",
                "10000",
                "11110",
                "10000",
                "10000",
                "11111"
            ],
            'F': [
                "11111",
                "10000",
                "10000",
                "11110",
                "10000",
                "10000",
                "10000"
            ],
            'G': [
                "01111",
                "10000",
                "10000",
                "10111",
                "10001",
                "10001",
                "01111"
            ],
            'H': [
                "10001",
                "10001",
                "10001",
                "11111",
                "10001",
                "10001",
                "10001"
            ],
            'I': [
                "11111",
                "00100",
                "00100",
                "00100",
                "00100",
                "00100",
                "11111"
            ],
            'J': [
                "11111",
                "00001",
                "00001",
                "00001",
                "00001",
                "10001",
                "01110"
            ],
            'K': [
                "10001",
                "10010",
                "10100",
                "11000",
                "10100",
                "10010",
                "10001"
            ],
            'L': [
                "10000",
                "10000",
                "10000",
                "10000",
                "10000",
                "10000",
                "11111"
            ],
            'M': [
                "10001",
                "11011",
                "10101",
                "10001",
                "10001",
                "10001",
                "10001"
            ],
            'N': [
                "10001",
                "11001",
                "10101",
                "10011",
                "10001",
                "10001",
                "10001"
            ],
            'O': [
                "01110",
                "10001",
                "10001",
                "10001",
                "10001",
                "10001",
                "01110"
            ],
            'P': [
                "11110",
                "10001",
                "10001",
                "11110",
                "10000",
                "10000",
                "10000"
            ],
            'R': [
                "11110",
                "10001",
                "10001",
                "11110",
                "10100",
                "10010",
                "10001"
            ],
            'S': [
                "01111",
                "10000",
                "10000",
                "01110",
                "00001",
                "00001",
                "11110"
            ],
            'T': [
                "11111",
                "00100",
                "00100",
                "00100",
                "00100",
                "00100",
                "00100"
            ],
            'U': [
                "10001",
                "10001",
                "10001",
                "10001",
                "10001",
                "10001",
                "01110"
            ],
            'V': [
                "10001",
                "10001",
                "10001",
                "10001",
                "10001",
                "01010",
                "00100"
            ],
            'W': [
                "10001",
                "10001",
                "10001",
                "10001",
                "10101",
                "11011",
                "10001"
            ],
            'X': [
                "10001",
                "10001",
                "01010",
                "00100",
                "01010",
                "10001",
                "10001"
            ],
            'Y': [
                "10001",
                "10001",
                "01010",
                "00100",
                "00100",
                "00100",
                "00100"
            ],
            'Z': [
                "11111",
                "00001",
                "00010",
                "00100",
                "01000",
                "10000",
                "11111"
            ],
            
            # Цифры
            '0': [
                "01110",
                "10001",
                "10011",
                "10101",
                "11001",
                "10001",
                "01110"
            ],
            '1': [
                "00100",
                "01100",
                "00100",
                "00100",
                "00100",
                "00100",
                "01110"
            ],
            '2': [
                "01110",
                "10001",
                "00001",
                "00010",
                "00100",
                "01000",
                "11111"
            ],
            '3': [
                "11110",
                "00001",
                "00001",
                "01110",
                "00001",
                "00001",
                "11110"
            ],
            '4': [
                "00010",
                "00110",
                "01010",
                "10010",
                "11111",
                "00010",
                "00010"
            ],
            '5': [
                "11111",
                "10000",
                "10000",
                "11110",
                "00001",
                "00001",
                "11110"
            ],
            '6': [
                "01110",
                "10000",
                "10000",
                "11110",
                "10001",
                "10001",
                "01110"
            ],
            '7': [
                "11111",
                "00001",
                "00010",
                "00100",
                "01000",
                "01000",
                "01000"
            ],
            '8': [
                "01110",
                "10001",
                "10001",
                "01110",
                "10001",
                "10001",
                "01110"
            ],
            '9': [
                "01110",
                "10001",
                "10001",
                "01111",
                "00001",
                "00001",
                "01110"
            ],
            
            # Символы
            '+': [
                "00100",
                "00100",
                "00100",
                "11111",
                "00100",
                "00100",
                "00100"
            ],
            '-': [
                "00000",
                "00000",
                "00000",
                "11111",
                "00000",
                "00000",
                "00000"
            ],
            '=': [
                "00000",
                "00000",
                "11111",
                "00000",
                "11111",
                "00000",
                "00000"
            ],
            '*': [
                "00100",
                "10101",
                "01110",
                "00100",
                "01110",
                "10101",
                "00100"
            ],
            '/': [
                "00001",
                "00001",
                "00010",
                "00100",
                "01000",
                "10000",
                "10000"
            ],
            '\\': [
                "10000",
                "10000",
                "01000",
                "00100",
                "00010",
                "00001",
                "00001"
            ]
        }
    
    def pattern_to_vector(self, pattern: List[str]) -> np.ndarray:
        """
        Преобразование паттерна в вектор
        
        Args:
            pattern: Список строк изображения
            
        Returns:
            Вектор признаков
        """
        vector = []
        for row in pattern:
            for char in row:
                vector.append(float(char))
        return np.array(vector)
    
    def vector_to_pattern(self, vector: np.ndarray, threshold: float = 0.5) -> List[str]:
        """
        Преобразование вектора в паттерн
        
        Args:
            vector: Вектор признаков
            threshold: Порог для бинаризации
            
        Returns:
            Список строк изображения
        """
        pattern = []
        for i in range(self.height):
            row = ""
            for j in range(self.width):
                idx = i * self.width + j
                value = 1 if vector[idx] >= threshold else 0
                row += str(value)
            pattern.append(row)
        return pattern
    
    def add_noise(self, pattern: List[str], noise_level: float = 0.1) -> List[str]:
        """
        Добавление шума к паттерну
        
        Args:
            pattern: Исходный паттерн
            noise_level: Уровень шума (0-1)
            
        Returns:
            Паттерн с шумом
        """
        noisy_pattern = []
        for row in pattern:
            noisy_row = ""
            for char in row:
                if random.random() < noise_level:
                    noisy_row += "1" if char == "0" else "0"
                else:
                    noisy_row += char
            noisy_pattern.append(noisy_row)
        return noisy_pattern
    
    def create_training_dataset(self, symbols: List[str] = None, 
                               copies_per_symbol: int = 5,
                               noise_levels: List[float] = None) -> Tuple[np.ndarray, List[str]]:
        """
        Создание обучающего набора данных
        
        Args:
            symbols: Список символов для включения в датасет
            copies_per_symbol: Количество копий каждого символа
            noise_levels: Уровни шума для генерации вариаций
            
        Returns:
            Кортеж (векторы данных, метки символов)
        """
        if symbols is None:
            symbols = list(self.patterns.keys())
        
        if noise_levels is None:
            noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2]
        
        data_vectors = []
        labels = []
        
        for symbol in symbols:
            original_pattern = self.patterns[symbol]
            
            # Добавляем оригинальный паттерн
            vector = self.pattern_to_vector(original_pattern)
            data_vectors.append(vector)
            labels.append(symbol)
            
            # Добавляем зашумленные варианты
            for i in range(copies_per_symbol - 1):
                noise_level = noise_levels[i % len(noise_levels)]
                noisy_pattern = self.add_noise(original_pattern, noise_level)
                vector = self.pattern_to_vector(noisy_pattern)
                data_vectors.append(vector)
                labels.append(f"{symbol}_noise{i+1}")
        
        return np.array(data_vectors), labels
    
    def create_test_dataset(self, symbols: List[str] = None,
                           noise_level: float = 0.15) -> Tuple[np.ndarray, List[str]]:
        """
        Создание тестового набора данных
        
        Args:
            symbols: Список символов для тестирования
            noise_level: Уровень шума для тестовых данных
            
        Returns:
            Кортеж (векторы данных, метки символов)
        """
        if symbols is None:
            symbols = ['A', 'B', 'C', '0', '1', '2', '+', '*']
        
        data_vectors = []
        labels = []
        
        for symbol in symbols:
            original_pattern = self.patterns[symbol]
            noisy_pattern = self.add_noise(original_pattern, noise_level)
            vector = self.pattern_to_vector(noisy_pattern)
            data_vectors.append(vector)
            labels.append(f"{symbol}_test")
        
        return np.array(data_vectors), labels
    
    def get_symbol_info(self) -> Dict:
        """
        Получение информации о доступных символах
        
        Returns:
            Словарь с информацией о символах
        """
        total_patterns = len(self.patterns)
        letters = sum(1 for s in self.patterns.keys() if s.isalpha())
        digits = sum(1 for s in self.patterns.keys() if s.isdigit())
        symbols = total_patterns - letters - digits
        
        return {
            'total_patterns': total_patterns,
            'letters': letters,
            'digits': digits,
            'symbols': symbols,
            'image_size': self.image_size,
            'dimensions': f"{self.height}x{self.width}"
        }
    
    def visualize_pattern(self, pattern: List[str] = None, vector: np.ndarray = None):
        """
        Визуализация паттерна в консоли
        
        Args:
            pattern: Паттерн в виде списка строк
            vector: Вектор признаков
        """
        if vector is not None:
            pattern = self.vector_to_pattern(vector, threshold=0.5)
        
        if pattern is None:
            print("Паттерн не указан")
            return
        
        print("+" + "-" * (self.width * 2 + 1) + "+")
        for row in pattern:
            line = "| " + " ".join("█" if char == "1" else " " for char in row) + " |"
            print(line)
        print("+" + "-" * (self.width * 2 + 1) + "+")
    
    def compare_patterns(self, original: np.ndarray, reconstructed: np.ndarray, 
                        threshold: float = 0.5) -> Dict:
        """
        Сравнение оригинального и восстановленного паттернов
        
        Args:
            original: Оригинальный вектор
            reconstructed: Восстановленный вектор
            threshold: Порог для бинаризации
            
        Returns:
            Словарь с метриками сравнения
        """
        orig_binary = (original >= threshold).astype(int)
        recon_binary = (reconstructed >= threshold).astype(int)
        
        # Вычисление метрик
        total_pixels = len(orig_binary)
        correct_pixels = np.sum(orig_binary == recon_binary)
        accuracy = correct_pixels / total_pixels
        
        # Пиксели, которые были 1 и остались 1
        true_positives = np.sum((orig_binary == 1) & (recon_binary == 1))
        # Пиксели, которые были 0 и остались 0
        true_negatives = np.sum((orig_binary == 0) & (recon_binary == 0))
        # Пиксели, которые были 1, но стали 0
        false_negatives = np.sum((orig_binary == 1) & (recon_binary == 0))
        # Пиксели, которые были 0, но стали 1
        false_positives = np.sum((orig_binary == 0) & (recon_binary == 1))
        
        return {
            'accuracy': accuracy,
            'correct_pixels': correct_pixels,
            'total_pixels': total_pixels,
            'true_positives': true_positives,
            'true_negatives': true_negatives,
            'false_negatives': false_negatives,
            'false_positives': false_positives,
            'mse': np.mean((original - reconstructed) ** 2)
        }
