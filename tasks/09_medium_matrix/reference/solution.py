def transpose(matrix):
    rows = len(matrix)
    cols = len(matrix[0])
    return [[matrix[r][c] for r in range(rows)] for c in range(cols)]


def matrix_multiply(a, b):
    if len(a[0]) != len(b):
        raise ValueError("inner dimensions do not match")
    result = []
    for row in a:
        new_row = []
        for c in range(len(b[0])):
            new_row.append(sum(row[k] * b[k][c] for k in range(len(b))))
        result.append(new_row)
    return result
