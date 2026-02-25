from collections import Counter


def hamming_distance(a, b):
    return sum(d1 != d2 for d1, d2 in zip(a, b))


def sequential_cluster(numbers, max_distance=3):
    """
    Sequential clustering.
    Only compare neighbour numbers.
    Order preserved.
    """

    if not numbers:
        return []

    # Filter valid 8-digit numbers
    numbers = [n for n in numbers if len(n) == 8 and n.isdigit()]

    result = []
    current_cluster = [numbers[0]]

    for i in range(1, len(numbers)):

        prev = numbers[i - 1]
        curr = numbers[i]

        if hamming_distance(prev, curr) <= max_distance:
            current_cluster.append(curr)
        else:
            # finalize current cluster
            most_common = Counter(current_cluster).most_common(1)[0][0]
            result.append(most_common)

            # start new cluster
            current_cluster = [curr]

    # finalize last cluster
    if current_cluster:
        most_common = Counter(current_cluster).most_common(1)[0][0]
        result.append(most_common)

    return result
