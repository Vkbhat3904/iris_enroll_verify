def check_liveness(iris_positions, threshold=5):
    """
    Motion-based liveness check
    """
    if len(iris_positions) < 2:
        return False
    movement = sum(abs(iris_positions[i][0] - iris_positions[i-1][0])
                   for i in range(1, len(iris_positions)))
    return movement > threshold
