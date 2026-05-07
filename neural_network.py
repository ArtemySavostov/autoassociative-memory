import numpy as np
import json
import pickle
from typing import List, Tuple, Optional


class AutoassociativeNetwork:
    """
    Автоассоциативная нейронная сеть с архитектурой "персептрон с узким горлом"
    для восстановления, компрессии и декомпрессии данных
    """
    
    def __init__(self, input_size: int, hidden_size: int, learning_rate: float = 0.01):
        """
        Инициализация сети
        
        Args:
            input_size: Размер входного и выходного слоя
            hidden_size: Размер скрытого слоя (узкое горло)
            learning_rate: Скорость обучения
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        
        # Инициализация весов методом Xavier
        limit_encoder = np.sqrt(6 / (input_size + hidden_size))
        self.weights_encoder = np.random.uniform(-limit_encoder, limit_encoder, 
                                                 (input_size, hidden_size))
        self.bias_encoder = np.zeros(hidden_size)
        
        limit_decoder = np.sqrt(6 / (hidden_size + input_size))
        self.weights_decoder = np.random.uniform(-limit_decoder, limit_decoder, 
                                                 (hidden_size, input_size))
        self.bias_decoder = np.zeros(input_size)
        
        # Для хранения истории обучения
        self.training_history = []
    
    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Сигмоидная функция активации"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        """Производная сигмоидной функции"""
        s = self.sigmoid(x)
        return s * (1 - s)
    
    def encode(self, inputs: np.ndarray) -> np.ndarray:
        """
        Кодирование входных данных в сжатое представление
        
        Args:
            inputs: Входной вектор
            
        Returns:
            Сжатое представление (код)
        """
        hidden_input = np.dot(inputs, self.weights_encoder) + self.bias_encoder
        hidden_output = self.sigmoid(hidden_input)
        return hidden_output
    
    def decode(self, encoded: np.ndarray) -> np.ndarray:
        """
        Декодирование сжатого представления в восстановленные данные
        
        Args:
            encoded: Сжатое представление
            
        Returns:
            Восстановленный выходной вектор
        """
        output_input = np.dot(encoded, self.weights_decoder) + self.bias_decoder
        output = self.sigmoid(output_input)
        return output
    
    def forward(self, inputs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Прямое распространение через всю сеть
        
        Args:
            inputs: Входной вектор
            
        Returns:
            Кортеж (hidden_output, final_output, encoded_data)
        """
        hidden_output = self.encode(inputs)
        final_output = self.decode(hidden_output)
        return hidden_output, final_output, hidden_output
    
    def backward(self, inputs: np.ndarray, hidden_output: np.ndarray, 
                 final_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Обратное распространение ошибки и вычисление градиентов
        
        Args:
            inputs: Входной вектор
            hidden_output: Выход скрытого слоя
            final_output: Выходной слой
            
        Returns:
            Градиенты для обновления весов
        """
        # Ошибка на выходе
        output_error = inputs - final_output
        
        # Градиент для выходного слоя
        output_delta = output_error * self.sigmoid_derivative(final_output)
        
        # Ошибка на скрытом слое
        hidden_error = np.dot(output_delta, self.weights_decoder.T)
        hidden_delta = hidden_error * self.sigmoid_derivative(hidden_output)
        
        # Градиенты весов
        grad_weights_decoder = np.outer(hidden_output, output_delta)
        grad_bias_decoder = output_delta
        
        grad_weights_encoder = np.outer(inputs, hidden_delta)
        grad_bias_encoder = hidden_delta
        
        return (grad_weights_encoder, grad_bias_encoder, 
                grad_weights_decoder, grad_bias_decoder)
    
    def train_batch(self, inputs: np.ndarray, epochs: int = 1000, 
                   batch_size: int = 32, verbose: bool = True) -> List[float]:
        """
        Обучение сети методом мини-батчей
        
        Args:
            inputs: Обучающая выборка
            epochs: Количество эпох
            batch_size: Размер батча
            verbose: Вывод прогресса
            
        Returns:
            Список ошибок по эпохам
        """
        n_samples = len(inputs)
        errors = []
        
        for epoch in range(epochs):
            epoch_error = 0.0
            
            # Перемешивание данных
            indices = np.random.permutation(n_samples)
            
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:min(i + batch_size, n_samples)]
                batch_inputs = inputs[batch_indices]
                
                # Накопление градиентов для батча
                batch_grad_weights_encoder = np.zeros_like(self.weights_encoder)
                batch_grad_bias_encoder = np.zeros_like(self.bias_encoder)
                batch_grad_weights_decoder = np.zeros_like(self.weights_decoder)
                batch_grad_bias_decoder = np.zeros_like(self.bias_decoder)
                
                batch_error = 0.0
                
                for sample_input in batch_inputs:
                    # Прямое распространение
                    hidden_output, final_output, _ = self.forward(sample_input)
                    
                    # Вычисление ошибки
                    sample_error = np.mean((sample_input - final_output) ** 2)
                    batch_error += sample_error
                    
                    # Обратное распространение
                    (grad_weights_encoder, grad_bias_encoder, 
                     grad_weights_decoder, grad_bias_decoder) = self.backward(
                        sample_input, hidden_output, final_output)
                    
                    # Накопление градиентов
                    batch_grad_weights_encoder += grad_weights_encoder
                    batch_grad_bias_encoder += grad_bias_encoder
                    batch_grad_weights_decoder += grad_weights_decoder
                    batch_grad_bias_decoder += grad_bias_decoder
                
                # Обновление весов
                batch_size_actual = len(batch_indices)
                self.weights_encoder += self.learning_rate * batch_grad_weights_encoder / batch_size_actual
                self.bias_encoder += self.learning_rate * batch_grad_bias_encoder / batch_size_actual
                self.weights_decoder += self.learning_rate * batch_grad_weights_decoder / batch_size_actual
                self.bias_decoder += self.learning_rate * batch_grad_bias_decoder / batch_size_actual
                
                epoch_error += batch_error
            
            # Средняя ошибка по эпохе
            avg_error = epoch_error / n_samples
            errors.append(avg_error)
            
            if verbose and epoch % 100 == 0:
                print(f"Эпоха {epoch}, Ошибка: {avg_error:.6f}")
        
        self.training_history = errors
        return errors
    
    def compress(self, inputs: np.ndarray) -> np.ndarray:
        """
        Компрессия данных (только кодирование)
        
        Args:
            inputs: Входные данные
            
        Returns:
            Сжатые данные
        """
        return self.encode(inputs)
    
    def decompress(self, compressed_data: np.ndarray) -> np.ndarray:
        """
        Декомпрессия данных (только декодирование)
        
        Args:
            compressed_data: Сжатые данные
            
        Returns:
            Восстановленные данные
        """
        return self.decode(compressed_data)
    
    def reconstruct(self, inputs: np.ndarray) -> np.ndarray:
        """
        Полное восстановление данных
        
        Args:
            inputs: Входные данные
            
        Returns:
            Восстановленные данные
        """
        _, final_output, _ = self.forward(inputs)
        return final_output
    
    def calculate_compression_ratio(self) -> float:
        """
        Вычисление коэффициента компрессии
        
        Returns:
            Коэффициент компрессии
        """
        original_size = self.input_size
        compressed_size = self.hidden_size
        return original_size / compressed_size
    
    def calculate_reconstruction_error(self, inputs: np.ndarray) -> float:
        """
        Вычисление средней ошибки восстановления
        
        Args:
            inputs: Тестовые данные
            
        Returns:
            Средняя квадратичная ошибка
        """
        reconstructed = self.reconstruct(inputs)
        return np.mean((inputs - reconstructed) ** 2)
    
    def save_network(self, filename: str):
        """
        Сохранение сети в файл
        
        Args:
            filename: Имя файла
        """
        network_data = {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'learning_rate': self.learning_rate,
            'weights_encoder': self.weights_encoder.tolist(),
            'bias_encoder': self.bias_encoder.tolist(),
            'weights_decoder': self.weights_decoder.tolist(),
            'bias_decoder': self.bias_decoder.tolist(),
            'training_history': self.training_history
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(network_data, f, indent=2)
    
    def load_network(self, filename: str):
        """
        Загрузка сети из файла
        
        Args:
            filename: Имя файла
        """
        with open(filename, 'r', encoding='utf-8') as f:
            network_data = json.load(f)
        
        self.input_size = network_data['input_size']
        self.hidden_size = network_data['hidden_size']
        self.learning_rate = network_data['learning_rate']
        self.weights_encoder = np.array(network_data['weights_encoder'])
        self.bias_encoder = np.array(network_data['bias_encoder'])
        self.weights_decoder = np.array(network_data['weights_decoder'])
        self.bias_decoder = np.array(network_data['bias_decoder'])
        self.training_history = network_data.get('training_history', [])
    
    def get_network_info(self) -> dict:
        """
        Получение информации о сети
        
        Returns:
            Словарь с параметрами сети
        """
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'compression_ratio': self.calculate_compression_ratio(),
            'total_parameters': (self.input_size * self.hidden_size + self.hidden_size + 
                               self.hidden_size * self.input_size + self.input_size),
            'learning_rate': self.learning_rate
        }
