#!/usr/bin/env python3
"""
Requirements: pip install pmlb pandas
"""

import pandas as pd
from pmlb import fetch_data


def download_poker_dataset(output_file: str = "datasets/poker_dataset.csv") -> pd.DataFrame:
    try:
        # Загружаем датасет через PMLB
        dataset = fetch_data('1595_poker')

        # Сохраняем в CSV
        dataset.to_csv(output_file, index=False)
        print(f"Датасет успешно сохранён в {output_file}")
        print(f"Размер датасета: {dataset.shape[0]} строк, {dataset.shape[1]} столбцов")
        return dataset

    except Exception as e:
        print(f"❌ Ошибка при загрузке датасета: {e}")
        raise


if __name__ == "__main__":
    download_poker_dataset()
