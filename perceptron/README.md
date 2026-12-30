# Perceptron Visualizer

A single perceptron, written from scratch in Python, that learns to separate points on either side of a line. A Matplotlib animation shows its decision boundary and input signals as it trains.

## Demo

The blue line is the target and the yellow line is what the perceptron has learned.

**Sample 30:** the boundary is still far from the target.

![Perceptron after 30 samples](images/sample-30.png)

**Sample 1000:** the boundary nearly matches the target.

![Perceptron after 1000 samples](images/sample-1000.png)

## How it works

The perceptron takes three inputs (`x`, `y` and a constant bias input), multiplies each by a weight and adds the results. It outputs `+1` if the sum is positive and `-1` otherwise.

After each sample, every weight is updated:

```
weight += (target - guess) * input * learning_rate
```

The weights only change when the guess is wrong. The learned boundary is the line where the weighted sum equals zero.

Two details help it learn:

- **Bias input of 100.** It matches the scale of `x` and `y`, which range from -100 to 100. With a bias input of 1, the line shifted up and down very slowly.
- **Decaying learning rate.** `0.0002 / (1 + n / 100)`, where `n` is the sample index, gives large corrections early and fine adjustments later.

## Running it

```bash
pip install matplotlib numpy
python perceptron.py
```

To learn a different line, change the function in the last line of the script:

```python
draw_perceptron(lambda x: -0.5*x + 40)
```

## Limitations

A single perceptron can only separate data with a straight line.
