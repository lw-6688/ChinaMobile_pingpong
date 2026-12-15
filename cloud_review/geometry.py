"""Table geometry helpers shared with the venue match analysis."""

import math

TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLE_ASPECT = TABLE_LENGTH / TABLE_WIDTH
NET_NEUTRAL_HALF = 0.06


def solve_linear(matrix, vector):
    size = len(vector)
    rows = [list(map(float, row)) + [float(rhs)] for row, rhs in zip(matrix, vector)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-12:
            raise ValueError("degenerate homography")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        for index in range(column, size + 1):
            rows[column][index] /= divisor
        for row in range(size):
            if row == column:
                continue
            factor = rows[row][column]
            if factor:
                for index in range(column, size + 1):
                    rows[row][index] -= factor * rows[column][index]
    return [rows[index][size] for index in range(size)]


def homography(source, target):
    matrix, vector = [], []
    for (x, y), (u, v) in zip(source, target):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        vector.append(u)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        vector.append(v)
    values = solve_linear(matrix, vector)
    return ((values[0], values[1], values[2]),
            (values[3], values[4], values[5]),
            (values[6], values[7], 1.0))


def project(matrix, x, y):
    if matrix is None:
        return None
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(denominator) < 1e-9:
        return None
    u = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
    v = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def table_homography(quad):
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    return homography([(float(x), float(y)) for x, y in quad], corners)


def valid_quad(quad, width=1920.0, height=1080.0):
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return False
    try:
        points = [(float(point[0]), float(point[1])) for point in quad]
    except (TypeError, ValueError, IndexError):
        return False
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        return False
    margin_x, margin_y = 0.15 * width, 0.15 * height
    if any(x < -margin_x or x > width + margin_x or y < -margin_y or y > height + margin_y
           for x, y in points):
        return False
    area = 0.0
    signs = []
    for index in range(4):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % 4]
        x2, y2 = points[(index + 2) % 4]
        area += x0 * y1 - x1 * y0
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        signs.append(cross)
    if abs(area) < 0.002 * width * height:
        return False
    return all(value > 0 for value in signs) or all(value < 0 for value in signs)


def classify_landing(matrix, frame, x, y):
    output = {"f": int(frame), "x": round(float(x), 1), "y": round(float(y), 1),
              "u": None, "v": None, "side": None, "depth": None, "lateral": None}
    position = project(matrix, x, y)
    if position is None:
        return output
    u, v = position
    if not (math.isfinite(u) and math.isfinite(v)):
        return output
    if not (-0.05 <= u <= 1.05 and -0.05 <= v <= 1.05):
        return output
    cu, cv = min(1.0, max(0.0, u)), min(1.0, max(0.0, v))
    output["u"], output["v"] = round(cu, 4), round(cv, 4)
    if abs(cu - 0.5) >= NET_NEUTRAL_HALF:
        output["side"] = "left" if cu < 0.5 else "right"
        distance = abs(cu - 0.5) * 2.0
        output["depth"] = "short" if distance < 1 / 3 else "mid" if distance < 2 / 3 else "deep"
        output["lateral"] = "left" if cv < 1 / 3 else "center" if cv < 2 / 3 else "right"
    return output
