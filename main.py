import pandas as pd
import numpy as np
import json
import time

def process_data():
    # Generate synthetic data
    num_rows = 1000
    index = pd.MultiIndex.from_product([['A', 'B'], [1, 2, 3]], names=['Category', 'Subcategory'])
    data = {
        'col1': np.random.rand(len(index) * num_rows),
        'col2': np.random.randint(0, 100, len(index) * num_rows),
        'json_col': [json.dumps({'feature1': np.random.rand(), 'feature2': np.random.randint(0, 5)}) for _ in range(len(index) * num_rows)]
    }
    df = pd.DataFrame(data, index=pd.concat([index.to_frame().reset_index(drop=True)] * num_rows).set_index(['Category', 'Subcategory']).index)

    # Data Cleaning and Transformation
    start_time = time.time()

    # 1. Handle JSON column
    df['json_col'] = df['json_col'].apply(json.loads)
    df['feature1'] = df['json_col'].apply(lambda x: x['feature1'])
    df['feature2'] = df['json_col'].apply(lambda x: x['feature2'])
    df = df.drop('json_col', axis=1)

    # 2. Data type conversion
    df['col2'] = df['col2'].astype('float32')

    # 3. Grouping and Aggregation
    grouped_df = df.groupby(['Category', 'Subcategory']).agg({
        'col1': 'mean',
        'col2': 'sum',
        'feature1': 'median',
        'feature2': 'max'
    })

    # 4. Feature Engineering
    grouped_df['combined_feature'] = grouped_df['col1'] * grouped_df['feature1']

    end_time = time.time()
    processing_time = end_time - start_time

    print("Processed DataFrame:")
    print(grouped_df.head())
    print(f"\nProcessing time: {processing_time:.4f} seconds")

if __name__ == "__main__":
    process_data()