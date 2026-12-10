import duckdb

from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

parquet_path = str(DATA_DIR / "*.parquet")

con = duckdb.connect()

query = f"""
SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT hash(
        step, type, amount, nameOrig,
        oldbalanceOrg, newbalanceOrig,
        nameDest, oldbalanceDest,
        newbalanceDest, isFraud,
        isFlaggedFraud
    )) AS unique_records
FROM read_parquet('{parquet_path}')
"""

result = con.execute(query).fetchone()

total_records = result[0]
unique_records = result[1]

duplicates = total_records - unique_records

print("\nGLOBAL DUPLICATE ANALYSIS")
print("=" * 55)

print("Total Records:", total_records)
print("Unique Records:", unique_records)
print("Duplicate Records:", duplicates)

print(
    "Duplicate Percentage:",
    round(duplicates / total_records * 100, 4),
    "%"
)

print("\nGLOBAL DUPLICATE ANALYSIS COMPLETED")

con.close()