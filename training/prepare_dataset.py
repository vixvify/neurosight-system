import asyncio
from pathlib import Path
from ultralytics.data.converter import convert_ndjson_to_yolo

ROOT = Path(__file__).resolve().parents[1]


async def main():
    yaml_path = await convert_ndjson_to_yolo(
        ROOT / "datasets" / "brain-tumor.ndjson",
        output_path=ROOT / "datasets",
    )

    print(f"Dataset ready: {yaml_path}")


if __name__ == "__main__":
    asyncio.run(main())