import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

random.seed(42)


class Perceptron:
    def __init__(self, total_inputs, learning_const):
        self.weights = [
            random.uniform(-1, 1) for _ in range(total_inputs)
        ]
        self.learning_constant = learning_const

    def activate(self, value):
        return 1 if value > 0 else -1

    def feedForward(self, inputs):
        self.contributions = [
            x * w for x, w in zip(inputs, self.weights)
        ]
        self.total = sum(self.contributions)
        return self.activate(self.total)

    def train(self, inputs, desired):


        guess = self.feedForward(inputs)
        error = desired - guess

        for i in range(len(self.weights)):
            self.weights[i] += (
                error * inputs[i] * self.learning_constant
            )


def draw_perceptron(f, num_samples=None, bias=100):
    perceptron = Perceptron(3, 0.0001)

    training = [
        [random.uniform(-100, 100),
         random.uniform(-100, 100), bias]
        for _ in range(1000 if num_samples is None else num_samples)
    ]

    fig, (ax_data, ax_net) = plt.subplots(
        1, 2, figsize=(13, 6)
    )
    fig.patch.set_facecolor("#050b16")

    # Node positions
    inputs = [(0, 2), (0, 1), (0, 0)]
    output = (3, 1)

    # Training data and true labels
    xs = [d[0] for d in training]
    ys = [d[1] for d in training]
    point_colors = [
        "#4daaff" if y > f(x) else "#ff6868"
        for x, y in zip(xs, ys)
    ]


    def draw(frame):
        sample = training[frame]
        x, y, _ = sample
        desired = 1 if y > f(x) else -1

        # Capture prediction and contributions before updating weights
        guess = perceptron.feedForward(sample)
        contributions = perceptron.contributions.copy()
        total = perceptron.total
        weights = perceptron.weights.copy()

        ax_data.clear()
        ax_net.clear()

        # LEFT: classification
        ax_data.set_facecolor("#050b16")
        ax_data.scatter(xs, ys, c=point_colors, s=9, alpha=0.55)

        ax_data.plot(
            [-100, 100], [f(-100), f(100)],
            color="#35baff", label="Target boundary"
        )

        # Draw w0*x + w1*y + w2 = 0
        if abs(weights[1]) > 1e-8:
            xx = np.array([-100, 100])
            yy = -(weights[0] * xx + weights[2]*bias) / weights[1]
            ax_data.plot(xx, yy, color="#ffd35c",
                         label="Perceptron boundary")
        elif abs(weights[0]) > 1e-8:
            ax_data.axvline(
                -weights[2] * bias / weights[0], color="#ffd35c",
                label="Perceptron boundary"
            )

        ax_data.scatter(
            [x], [y], s=140, facecolors="none",
            edgecolors="white", linewidths=2, zorder=5
        )

        ax_data.set_xlim(-100, 100)
        ax_data.set_ylim(-100, 100)
        ax_data.set_title(f"Training sample {frame + 1}", color="white")
        ax_data.tick_params(colors="white")
        ax_data.legend(loc="lower right", fontsize=8)

        # RIGHT: neural network
        ax_net.set_facecolor("#050b16")
        ax_net.set_xlim(-1, 4)
        ax_net.set_ylim(-0.7, 2.7)
        ax_net.axis("off")

        # Normalize contributions for display
        maximum = max(abs(c) for c in contributions) + 1e-9

        for i, ((nx, ny), contribution) in enumerate(
            zip(inputs, contributions)
        ):
            brightness = abs(contribution) / maximum
            color = "#35baff" if contribution >= 0 else "#ff6868"

            # Connection glow
            ax_net.plot(
                [nx, output[0]], [ny, output[1]],
                color=color, linewidth=8,
                alpha=0.10 * brightness
            )

            # Main connection
            ax_net.plot(
                [nx, output[0]], [ny, output[1]],
                color=color,
                linewidth=0.8 + 3 * brightness,
                alpha=0.2 + 0.8 * brightness
            )

            # Input node glow
            ax_net.scatter(
                [nx], [ny], s=1100,
                color=color, alpha=0.12, zorder=3
            )
            ax_net.scatter(
                [nx], [ny], s=350,
                color=color, edgecolors="white", zorder=4
            )

            ax_net.text(
                nx - 0.25, ny,
                f"{['x', 'y', 'Bias'][i]}\n{sample[i]:.1f}",
                color="white", ha="right", va="center"
            )

            ax_net.text(
                1.0, 0.25 * ny + 0.75,
                "", color="white"
            )

        # Output node
        out_color = "#72dc91" if guess == 1 else "#ff6868"

        ax_net.scatter(
            [output[0]], [output[1]], s=1500,
            color=out_color, alpha=0.15, zorder=3
        )
        ax_net.scatter(
            [output[0]], [output[1]], s=500,
            color=out_color, edgecolors="white", zorder=4
        )

        ax_net.text(
            3.35, 1, f"Output\n{guess:+d}",
            color=out_color, va="center"
        )

        ax_net.set_title("Perceptron activity", color="white")
        ax_net.text(
            1.5, -0.45,
            f"Weighted sum: {total:.2f}  |  Target: {desired:+d}",
            color="white", ha="center"
        )

        perceptron.learning_constant = 0.0002 / (1 + frame / 100)
        # Train after displaying the current prediction
        perceptron.train(sample, desired)


    plt.tight_layout()

    ani = FuncAnimation(
        fig, draw,
        frames=len(training),
        interval=10,
        repeat=False
    )

    plt.show()
draw_perceptron(lambda x: -0.5*x + 40)