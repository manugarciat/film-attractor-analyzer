import polars as pl
import json
import sys
import os

def json_to_parquet(json_path, parquet_path):
    print(f"Converting {json_path} to {parquet_path}...")
    try:
        # Load JSON manually because standard pl.read_json expects newline delimited or specific format
        # and we want to be safe with standard list-of-dicts JSON
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        df = pl.DataFrame(data)
        df.write_parquet(parquet_path)
        print("Conversion successful.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python script.py input.json output.parquet")
        sys.exit(1)
    json_to_parquet(sys.argv[1], sys.argv[2])
