def linear_lr(step: int, total_steps: int, initial_lr: float, final_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """
    Returns the learning rate as a float.
    """
    if warmup_steps == 0:
        if step < total_steps:
            ans = initial_lr + ((step / total_steps) * (final_lr - initial_lr))
            return ans
        else:
            return final_lr

    if step < warmup_steps:
        return initial_lr * (step / warmup_steps)
    elif step < total_steps and step >= warmup_steps:
        adjusted_step = step - warmup_steps
        adjusted_total_step = total_steps - warmup_steps
        ans = initial_lr + ((adjusted_step / adjusted_total_step) * (final_lr - initial_lr))
        return ans
    else:
        return final_lr