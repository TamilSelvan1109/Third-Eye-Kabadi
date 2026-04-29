import numpy as np


class KalmanTracker:
    """6-state Kalman filter: [x, y, vx, vy, ax, ay] with constant-acceleration model."""

    def __init__(self, initial_position):
        x, y = initial_position
        self.state = np.array([x, y, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self.F = np.array([
            [1, 0, 1, 0, 0.5, 0  ],
            [0, 1, 0, 1, 0,   0.5],
            [0, 0, 1, 0, 1,   0  ],
            [0, 0, 0, 1, 0,   1  ],
            [0, 0, 0, 0, 1,   0  ],
            [0, 0, 0, 0, 0,   1  ],
        ], dtype=np.float64)

        self.H = np.zeros((2, 6), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = 1.0

        self.Q = np.diag([0.5, 0.5, 1.0, 1.0, 2.0, 2.0])
        self.R = np.eye(2, dtype=np.float64) * 4.0
        self.P = np.eye(6, dtype=np.float64) * 10.0

    def predict(self):
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return (int(self.state[0]), int(self.state[1]))

    def update(self, measurement):
        z = np.array(measurement, dtype=np.float64)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ (z - self.H @ self.state)
        self.P = (np.eye(6) - K @ self.H) @ self.P
