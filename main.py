
from config import (
    PROJECT_NAME,
    PROJECT_VERSION,
    BASE_DIR,
    DEVICE
)


def main():

    print("=" * 55)
    print(f"       {PROJECT_NAME}")
    print(" Deep Learning-Based Temporal Behavioral Analysis")
    print("=" * 55)

    print(f"\nProject Version : {PROJECT_VERSION}")
    print(f"Project Path    : {BASE_DIR}")
    print(f"Processing Unit : {DEVICE}")

    print("\nProject initialized successfully!")

    print("\nDevelopment Pipeline:")
    print("1. Dataset Collection")
    print("2. Data Preprocessing")
    print("3. Temporal Feature Engineering")
    print("4. Sequence Generation")
    print("5. Model Training")
    print("6. Model Evaluation")
    print("7. Streamlit Dashboard")

    print("\nEnvironment is ready!")


if __name__ == "__main__":
    main()
