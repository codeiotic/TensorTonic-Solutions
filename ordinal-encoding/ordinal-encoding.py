def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    # Write code here
    op = values
    for i in range(len(values)):
        for j in range(len(ordering)):
            if (values[i] == ordering[j]):
                op[i] = j
    return op