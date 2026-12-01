# Tutorial for Traffic Time-series Prediction

This tutorial covers **one-step-ahead forecasting** in **traffic time series data**. The key features of this project include:

1. Sliding windows for sampling traffic sequence data, which enhances the model's ability to understand and predict future trends effectively.
2. A comprehensive suite of deep learning models - RNN, GRU, LSTM, and Transformer - to facilitate robust modeling, training, and evaluation of forecasting performances.

If you find this project useful, please consider giving it a star :star: — it helps!

## Project Setup and Execution Guide

### Spyder on Imperial lab computers

Open the locally installed Spyder IDE. All required Python packages are already installed in the lab environment, so you can skip the installation steps.

**GTAs provide support only for Spyder.**

### VS Code or another environment

Install the required packages in the Python environment you will use to run the scripts. The tutorial uses PyTorch (`torch`), NumPy (`numpy`), pandas (`pandas`), scikit-learn (`scikit-learn`), and Matplotlib (`matplotlib`).

Select your project's Python interpreter in your editor. In a terminal using the same environment, run

```bash
python -m pip install torch numpy pandas scikit-learn matplotlib
```

### Run the tutorial

In Spyder, open `preprocessing.py` and press **F5**, then open `main.py` and press **F5** again. Rerun `preprocessing.py` after changing the data split, window size, or forecast horizon.

If you are using a terminal, run these commands from the project folder

```bash
python preprocessing.py
python main.py
```

Preprocessing uses January and February 2011 for training and March 2011 for testing.
Each window uses 12 consecutive five-minute readings to predict the next reading
(5 minutes ahead). Windows stay within a single split and a continuous run of readings.
The supplied CSV yields 16,980 training windows and 8,916 test windows.

---

Thank you for making it to the end! If you found this helpful, please don't forget to give us a star :star:!
------------------------------------------------------------------------------------------------------



