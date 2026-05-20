import numpy as np
import matplotlib.pyplot as plt

raw_intensity = np.array([
    1.471429, 1.267974, 1.6, 1.926421, 1.639344, 1.388889, 1.1, 1.2, 
    1.723529, 1.393333, 1.905263, 1.707317, 1.275168, 0.989474, 0.987448, 
    0.900901, 0.971429, 1.158879, 1.0, 0.71875, 0.606061, 0.57554, 
    0.95114, 1.428571, 1.416667, 1.265823, 1.273885, 0.913907, 0.632911, 
    0.72956, 0.91954, 1.2375, 1.548387, 1.586667, 1.1, 0.992481, 
    0.727273, 0.585774, 0.7, 0.764706, 0.814815, 0.901408, 0.623188, 
    0.292994, 0.3125, 0.2875, 0.426667, 0.817518, 0.848921, 0.765217, 
    0.815789, 0.5, 0.77707, 0.716981, 1.373134, 1.772152, 1.724138, 
    1.470588, 1.46, 1.347826, 1.146341
])

N = len(raw_intensity)

centered_intensity = raw_intensity - np.mean(raw_intensity)

time_signal_Y = np.fft.irfft(centered_intensity, n=N)

dt = 0.5

time_steps_X = np.arange(N) * dt

nomer_pika = np.argmax(np.abs(time_signal_Y))
tochnoe_vremya = time_steps_X[nomer_pika]

print(f"\n--- Обратное преобразование Фурье завершено ---")
print(f"Количество обработанных точек: {N}")
print(f"Главный физический пик сигнала обнаружен на: {tochnoe_vremya:.4e} см.")

plt.figure(figsize=(10, 5))

plt.plot(time_steps_X, time_signal_Y, color='darkgreen', linewidth=2, label='Восстановленный импульс')

plt.xlabel("z(sm)", fontsize=11)
plt.ylabel("Амплитуда сигнала (у.е.)", fontsize=11)

plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.show()