import csv
import random
from tkinter import filedialog


def load_csv():
    file_path = filedialog.askopenfilename(
        title='Load CSV',
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not file_path:
        return

    dataset=[]
    with open(file_path, "r") as f:
        reader = csv.reader(f, delimiter=';')
        next(reader)
        for row in reader:
            if any(v.strip() == "" for v in row):
                continue
            dataset.append([float(v) for v in row])
        return file_path, dataset

def normalize_dataset(dataset):
    columns = list(zip(*dataset))
    minmax = [(min(col), max(col)) for col in columns]

    normalized = []
    for row in dataset:
        norm_row = [
            (row[i] - minmax[i][0]) / (minmax[i][1] - minmax[i][0])
            if (minmax[i][1] - minmax[i][0]) != 0 else 0.0
            for i in range(len(row))
        ]
        normalized.append(norm_row)

    return normalized, minmax


def split_dataset(dataset, train_ratio):
    random.shuffle(dataset)
    total = len(dataset)
    train_end = int(train_ratio * total)
    train_set = dataset[:train_end]
    test_set = dataset[train_end:]
    return train_set, test_set

def prepare_data(dataset):
    data = []
    for row in dataset:
        inputs = row[:-1]
        target = [row[-1]]
        data.append((inputs, target))
    return data
