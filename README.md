# Linear Regression from Scratch

A simple linear regression model built in plain Python, without any ML libraries, to understand how models actually learn.

The model predicts a car's fuel efficiency (miles per gallon) from its weight, using the 7-car example from Google's [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course).

## What I built
- **Prediction:** `y = w·x + b`
- **Loss:** Mean Squared Error (MSE)
- **Gradients:** partial derivatives of MSE with respect to `w` and `b`
- **Gradient descent:** repeatedly step `w` and `b` opposite to the slope until the loss stops decreasing
- **Plots:** the loss curve and the final fitted line, using matplotlib

My implementation matches the course's worked example exactly (starting loss 303.71, slopes −119.7 and −34.3).

## Experiments with the learning rate

| Learning rate | Iterations | Result |
|---|---|---|
| 0.01 | 1,000 | Loss ≈ 12, still decreasing (not converged) |
| 0.01 | 20,000 | Converged: loss ≈ 1.46, w ≈ −4.57, b ≈ 33.6 |
| 0.05 | — | Reached a low loss in far fewer iterations |
| 0.2 | — | Diverged: loss exploded to ~10³⁰⁶, then NaN |

**Takeaway:** the learning rate controls step size. Too small is slow, too large overshoots the minimum and diverges, and the right value converges quickly.

## Run it
Open `linear_regression_from_scratch.ipynb` in Google Colab and run the cells from top to bottom.

## What's next
- Rewrite it with NumPy (vectorised)
- Train on a real dataset with more examples
- Compare results with scikit-learn's `LinearRegression`
