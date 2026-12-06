
import sys
import numpy as np
import pandas as pd
import matplotlib
import sklearn
import torch
import streamlit
import plotly

print("=" * 50)
print("PROCRASTINATIONSENSE ENVIRONMENT TEST")
print("=" * 50)

print("\nLibrary Versions:")
print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("Streamlit:", streamlit.__version__)
print("Plotly:", plotly.__version__)

print("\nTesting PyTorch CPU...")

a = torch.tensor([10, 20, 30])
b = torch.tensor([1, 2, 3])

result = a + b

print("Tensor Addition:", result)
print("Processing Device:", result.device)

assert result.tolist() == [11, 22, 33]
assert result.device.type == "cpu"

print("\n" + "=" * 50)
print("ALL TESTS PASSED!")
print("PROCRASTINATIONSENSE ENVIRONMENT IS READY!")
print("=" * 50)
