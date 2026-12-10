import logging
import shutil
from pathlib import Path

import pandas as pd

from config import RAW_DATA_PATH, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def load_data(file_path=RAW_DATA_PATH, chunksize=100000):

    try:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {file_path}")

        logger.info("Starting chunk-based data ingestion...")
        logger.info(f"Dataset path: {file_path}")

        output_dir = PROCESSED_DATA_DIR / "financial_fraud_data"

        # Remove previous processed output
        if output_dir.exists():
            shutil.rmtree(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        total_rows = 0

        for chunk_number, chunk in enumerate(
            pd.read_csv(file_path, chunksize=chunksize),
            start=1
        ):

            # Reduce memory usage
            chunk["type"] = chunk["type"].astype("category")

            output_path = output_dir / (
                f"part_{chunk_number:04d}.parquet"
            )

            chunk.to_parquet(
                output_path,
                engine="pyarrow",
                index=False
            )

            total_rows += len(chunk)

            logger.info(
                f"Processed chunk {chunk_number}: "
                f"{total_rows} rows"
            )

        logger.info("Data ingestion completed successfully.")
        logger.info(f"Total records processed: {total_rows}")
        logger.info(f"Parquet directory: {output_dir}")

        return output_dir

    except Exception as e:
        logger.error(f"Data ingestion failed: {e}")
        raise


if __name__ == "__main__":

    output_dir = load_data()

    print("\nDATA INGESTION COMPLETED")
    print("------------------------")
    print("Output directory:", output_dir)
    print("Directory exists:", output_dir.exists())
    print("Parquet files:", len(list(output_dir.glob("*.parquet"))))