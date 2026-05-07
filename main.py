import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import json

from neural_network import AutoassociativeNetwork
from data_generator import ImageDataGenerator


class AutoassociativeMemoryGUI:
    """
    Графический интерфейс для автоассоциативной памяти
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("Автоассоциативная память - Восстановление и компрессия данных")
        self.root.geometry("1200x800")
        
        # Инициализация компонентов
        self.data_generator = ImageDataGenerator()
        self.network = None
        self.training_data = None
        self.test_data = None
        self.training_labels = None
        self.test_labels = None
        
        # Параметры сети
        self.input_size = 35  # 7x5 пикселей
        self.hidden_size = 10  # Узкое горло
        
        self.setup_ui()
        
    def setup_ui(self):
        """Настройка пользовательского интерфейса"""
        
        # Создаем основные фреймы
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        info_frame = ttk.Frame(self.root, padding="10")
        info_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        visualization_frame = ttk.Frame(self.root, padding="10")
        visualization_frame.grid(row=0, column=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Настройка весов колонок
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.columnconfigure(2, weight=2)
        self.root.rowconfigure(0, weight=1)
        
        # === Панель управления ===
        ttk.Label(control_frame, text="Управление сетью", font=("Arial", 14, "bold")).grid(row=0, column=0, columnspan=2, pady=10)
        
        # Параметры сети
        ttk.Label(control_frame, text="Размер скрытого слоя:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.hidden_size_var = tk.IntVar(value=10)
        ttk.Spinbox(control_frame, from_=5, to=30, textvariable=self.hidden_size_var, width=10).grid(row=1, column=1, pady=5)
        
        ttk.Label(control_frame, text="Скорость обучения:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.learning_rate_var = tk.DoubleVar(value=0.01)
        ttk.Spinbox(control_frame, from_=0.001, to=0.1, increment=0.001, textvariable=self.learning_rate_var, width=10).grid(row=2, column=1, pady=5)
        
        ttk.Label(control_frame, text="Количество эпох:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.epochs_var = tk.IntVar(value=1000)
        ttk.Spinbox(control_frame, from_=100, to=5000, increment=100, textvariable=self.epochs_var, width=10).grid(row=3, column=1, pady=5)
        
        # Кнопки управления
        ttk.Button(control_frame, text="Создать сеть", command=self.create_network).grid(row=4, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        ttk.Button(control_frame, text="Загрузить данные", command=self.load_data).grid(row=5, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        ttk.Button(control_frame, text="Обучить сеть", command=self.train_network).grid(row=6, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        ttk.Button(control_frame, text="Тестировать", command=self.test_network).grid(row=7, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        ttk.Separator(control_frame, orient='horizontal').grid(row=8, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # Работа с файлами
        ttk.Label(control_frame, text="Работа с файлами", font=("Arial", 12, "bold")).grid(row=9, column=0, columnspan=2, pady=5)
        ttk.Button(control_frame, text="Сохранить сеть", command=self.save_network).grid(row=10, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        ttk.Button(control_frame, text="Загрузить сеть", command=self.load_network).grid(row=11, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # === Информационная панель ===
        ttk.Label(info_frame, text="Информация о сети", font=("Arial", 14, "bold")).grid(row=0, column=0, pady=10)
        
        self.info_text = tk.Text(info_frame, width=30, height=15, wrap=tk.WORD)
        self.info_text.grid(row=1, column=0, pady=5)
        
        # Прогресс обучения
        ttk.Label(info_frame, text="Прогресс обучения:", font=("Arial", 12, "bold")).grid(row=2, column=0, pady=10)
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(info_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=5)
        
        self.status_label = ttk.Label(info_frame, text="Готов к работе")
        self.status_label.grid(row=4, column=0, pady=5)
        
        # === Панель визуализации ===
        ttk.Label(visualization_frame, text="Визуализация результатов", font=("Arial", 14, "bold")).grid(row=0, column=0, pady=10)
        
        # Создаем фигуру для matplotlib
        self.fig, self.axes = plt.subplots(2, 3, figsize=(12, 8))
        self.fig.tight_layout(pad=3.0)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=visualization_frame)
        self.canvas.get_tk_widget().grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Кнопки визуализации
        viz_button_frame = ttk.Frame(visualization_frame)
        viz_button_frame.grid(row=2, column=0, pady=10)
        
        ttk.Button(viz_button_frame, text="Показать результаты", command=self.visualize_results).pack(side=tk.LEFT, padx=5)
        ttk.Button(viz_button_frame, text="Показать обучение", command=self.visualize_training).pack(side=tk.LEFT, padx=5)
        ttk.Button(viz_button_frame, text="Демонстрация компрессии", command=self.demonstrate_compression).pack(side=tk.LEFT, padx=5)
        
        # Инициализация информации
        self.update_info()
        
    def create_network(self):
        """Создание новой сети"""
        try:
            self.hidden_size = self.hidden_size_var.get()
            learning_rate = self.learning_rate_var.get()
            
            self.network = AutoassociativeNetwork(
                input_size=self.input_size,
                hidden_size=self.hidden_size,
                learning_rate=learning_rate
            )
            
            self.update_info()
            self.status_label.config(text="Сеть создана")
            messagebox.showinfo("Успех", f"Сеть создана с параметрами:\nВходной слой: {self.input_size}\nСкрытый слой: {self.hidden_size}\nКоэффициент компрессии: {self.input_size/self.hidden_size:.2f}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при создании сети: {str(e)}")
    
    def load_data(self):
        """Загрузка обучающих и тестовых данных"""
        try:
            # Создаем обучающий набор
            symbols = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
                      'N', 'O', 'P', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                      '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
            
            self.training_data, self.training_labels = self.data_generator.create_training_dataset(
                symbols=symbols[:20],  # Используем первые 20 символов
                copies_per_symbol=3,
                noise_levels=[0.0, 0.1, 0.15]
            )
            
            self.test_data, self.test_labels = self.data_generator.create_test_dataset(
                symbols=['A', 'B', 'C', '0', '1', '2', '+', '*'],
                noise_level=0.2
            )
            
            self.status_label.config(text=f"Данные загружены: {len(self.training_data)} обучающих, {len(self.test_data)} тестовых")
            messagebox.showinfo("Успех", f"Данные загружены:\nОбучающих примеров: {len(self.training_data)}\nТестовых примеров: {len(self.test_data)}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при загрузке данных: {str(e)}")
    
    def train_network(self):
        """Обучение сети в отдельном потоке"""
        if self.network is None:
            messagebox.showerror("Ошибка", "Сначала создайте сеть")
            return
        
        if self.training_data is None:
            messagebox.showerror("Ошибка", "Сначала загрузите данные")
            return
        
        def train_thread():
            try:
                self.status_label.config(text="Обучение...")
                epochs = self.epochs_var.get()
                
                # Обучение сети
                errors = self.network.train_batch(
                    self.training_data,
                    epochs=epochs,
                    batch_size=16,
                    verbose=False
                )
                
                # Обновление прогресса
                for i, error in enumerate(errors):
                    progress = (i + 1) / len(errors) * 100
                    self.progress_var.set(progress)
                    self.root.update()
                
                # Вычисление финальной ошибки
                final_error = self.network.calculate_reconstruction_error(self.training_data)
                
                self.status_label.config(text=f"Обучение завершено. Ошибка: {final_error:.6f}")
                messagebox.showinfo("Успех", f"Обучение завершено!\nФинальная ошибка: {final_error:.6f}")
                
            except Exception as e:
                messagebox.showerror("Ошибка", f"Ошибка при обучении: {str(e)}")
        
        # Запуск обучения в отдельном потоке
        thread = threading.Thread(target=train_thread)
        thread.daemon = True
        thread.start()
    
    def test_network(self):
        """Тестирование сети"""
        if self.network is None:
            messagebox.showerror("Ошибка", "Сначала создайте и обучите сеть")
            return
        
        if self.test_data is None:
            messagebox.showerror("Ошибка", "Сначала загрузите данные")
            return
        
        try:
            # Тестирование на тестовых данных
            test_error = self.network.calculate_reconstruction_error(self.test_data)
            
            # Демонстрация на нескольких примерах
            results = []
            for i in range(min(5, len(self.test_data))):
                original = self.test_data[i]
                reconstructed = self.network.reconstruct(original)
                compressed = self.network.compress(original)
                
                comparison = self.data_generator.compare_patterns(original, reconstructed)
                results.append({
                    'label': self.test_labels[i],
                    'original': original,
                    'reconstructed': reconstructed,
                    'compressed': compressed,
                    'metrics': comparison
                })
            
            # Вывод результатов
            result_text = f"Ошибка на тестовых данных: {test_error:.6f}\n\n"
            result_text += "Примеры восстановления:\n"
            
            for result in results:
                metrics = result['metrics']
                result_text += f"\n{result['label']}:\n"
                result_text += f"  Точность: {metrics['accuracy']:.2%}\n"
                result_text += f"  MSE: {metrics['mse']:.4f}\n"
                result_text += f"  Верно восстановлено пикселей: {metrics['correct_pixels']}/{metrics['total_pixels']}\n"
            
            messagebox.showinfo("Результаты тестирования", result_text)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при тестировании: {str(e)}")
    
    def visualize_results(self):
        """Визуализация результатов восстановления"""
        if self.network is None or self.test_data is None:
            messagebox.showerror("Ошибка", "Сначала создайте сеть и загрузите данные")
            return
        
        # Очистка осей
        for ax in self.axes.flat:
            ax.clear()
        
        # Выбор 6 примеров для визуализации
        examples = min(6, len(self.test_data))
        
        for i in range(examples):
            row = i // 3
            col = i % 3
            
            original = self.test_data[i]
            reconstructed = self.network.reconstruct(original)
            
            # Отображение оригинала
            ax = self.axes[row, col * 2] if col * 2 < 3 else self.axes[row + 1, (col * 2) % 3]
            orig_pattern = self.data_generator.vector_to_pattern(original)
            self.display_pattern(ax, orig_pattern, f"Оригинал: {self.test_labels[i]}")
            
            # Отображение восстановления
            if col * 2 + 1 < 3:
                recon_ax = self.axes[row, col * 2 + 1]
            else:
                recon_ax = self.axes[row + 1, (col * 2 + 1) % 3]
            
            recon_pattern = self.data_generator.vector_to_pattern(reconstructed)
            self.display_pattern(recon_ax, recon_pattern, f"Восстановление")
        
        self.fig.suptitle("Результаты восстановления образов", fontsize=16)
        self.canvas.draw()
    
    def visualize_training(self):
        """Визуализация процесса обучения"""
        if self.network is None or not self.network.training_history:
            messagebox.showerror("Ошибка", "Сначала обучите сеть")
            return
        
        # Очистка осей
        for ax in self.axes.flat:
            ax.clear()
        
        # График ошибки обучения
        ax = self.axes[0, 0]
        ax.plot(self.network.training_history)
        ax.set_title("Ошибка обучения")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("MSE")
        ax.grid(True)
        
        # Информация о сети
        ax = self.axes[0, 1]
        info = self.network.get_network_info()
        info_text = f"Параметры сети:\n\n"
        info_text += f"Входной слой: {info['input_size']}\n"
        info_text += f"Скрытый слой: {info['hidden_size']}\n"
        info_text += f"Компрессия: {info['compression_ratio']:.2f}x\n"
        info_text += f"Параметров: {info['total_parameters']}\n"
        info_text += f"Скорость обучения: {info['learning_rate']}"
        ax.text(0.1, 0.5, info_text, transform=ax.transAxes, fontsize=12, verticalalignment='center')
        ax.set_title("Информация о сети")
        ax.axis('off')
        
        # Пример компрессии
        if self.test_data is not None:
            ax = self.axes[0, 2]
            example = self.test_data[0]
            compressed = self.network.compress(example)
            decompressed = self.network.decompress(compressed)
            
            comparison = self.data_generator.compare_patterns(example, decompressed)
            comp_text = f"Пример компрессии:\n\n"
            comp_text += f"Размер оригинала: {len(example)}\n"
            comp_text += f"Размер сжатого: {len(compressed)}\n"
            comp_text += f"Коэффициент: {len(example)/len(compressed):.2f}x\n\n"
            comp_text += f"Точность восстановления: {comparison['accuracy']:.2%}\n"
            comp_text += f"MSE: {comparison['mse']:.4f}"
            ax.text(0.1, 0.5, comp_text, transform=ax.transAxes, fontsize=12, verticalalignment='center')
            ax.set_title("Компрессия данных")
            ax.axis('off')
        
        self.fig.suptitle("Анализ обучения и компрессии", fontsize=16)
        self.canvas.draw()
    
    def demonstrate_compression(self):
        """Демонстрация процесса компрессии и декомпрессии"""
        if self.network is None or self.test_data is None:
            messagebox.showerror("Ошибка", "Сначала создайте сеть и загрузите данные")
            return
        
        # Очистка осей
        for ax in self.axes.flat:
            ax.clear()
        
        # Выбор примеров для демонстрации
        examples = min(6, len(self.test_data))
        
        for i in range(examples):
            row = i // 3
            col = i % 3
            
            original = self.test_data[i]
            compressed = self.network.compress(original)
            decompressed = self.network.decompress(compressed)
            
            # Отображение оригинала
            ax = self.axes[row, col]
            orig_pattern = self.data_generator.vector_to_pattern(original)
            self.display_pattern(ax, orig_pattern, f"{self.test_labels[i]}\nСжато: {len(compressed)} → {len(original)}")
        
        self.fig.suptitle("Демонстрация компрессии образов", fontsize=16)
        self.canvas.draw()
    
    def display_pattern(self, ax, pattern, title):
        """Отображение паттерна на оси matplotlib"""
        # Преобразование паттерна в массив для отображения
        image_array = np.array([[int(pixel) for pixel in row] for row in pattern])
        
        ax.imshow(image_array, cmap='binary', interpolation='nearest')
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    
    def update_info(self):
        """Обновление информационной панели"""
        self.info_text.delete(1.0, tk.END)
        
        if self.network is None:
            info = "Сеть не создана"
        else:
            info = self.network.get_network_info()
            info_text = f"Параметры сети:\n\n"
            info_text += f"Входной слой: {info['input_size']}\n"
            info_text += f"Скрытый слой: {info['hidden_size']}\n"
            info_text += f"Компрессия: {info['compression_ratio']:.2f}x\n"
            info_text += f"Параметров: {info['total_parameters']}\n"
            info_text += f"Скорость обучения: {info['learning_rate']}\n\n"
            
            if self.training_data is not None:
                info_text += f"Обучающих примеров: {len(self.training_data)}\n"
            if self.test_data is not None:
                info_text += f"Тестовых примеров: {len(self.test_data)}\n"
            
            info_text += f"\nИнформация о данных:\n"
            data_info = self.data_generator.get_symbol_info()
            info_text += f"Всего символов: {data_info['total_patterns']}\n"
            info_text += f"Букв: {data_info['letters']}\n"
            info_text += f"Цифр: {data_info['digits']}\n"
            info_text += f"Символов: {data_info['symbols']}\n"
            info_text += f"Размер изображения: {data_info['dimensions']}"
            
            info = info_text
        
        self.info_text.insert(1.0, info)
    
    def save_network(self):
        """Сохранение сети в файл"""
        if self.network is None:
            messagebox.showerror("Ошибка", "Сеть не создана")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                self.network.save_network(filename)
                messagebox.showinfo("Успех", f"Сеть сохранена в {filename}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Ошибка при сохранении: {str(e)}")
    
    def load_network(self):
        """Загрузка сети из файла"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                self.network = AutoassociativeNetwork(35, 10)
                self.network.load_network(filename)
                self.update_info()
                messagebox.showinfo("Успех", f"Сеть загружена из {filename}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Ошибка при загрузке: {str(e)}")


def main():
    """Главная функция"""
    root = tk.Tk()
    app = AutoassociativeMemoryGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
