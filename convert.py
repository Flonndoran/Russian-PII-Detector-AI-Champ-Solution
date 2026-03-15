import csv

# Читаем исходный txt как CSV
with open('data.txt', 'r', encoding='utf-8') as infile:
    reader = csv.reader(infile)
    rows = list(reader)  # загружаем все строки

# Записываем в новый CSV-файл
with open('submit.csv', 'w', encoding='utf-8', newline='') as outfile:
    writer = csv.writer(outfile)
    writer.writerows(rows)

print("Файл output.csv успешно создан!")