def truncate_log_payload(obj, max_str_len=50, max_list_len=2):
    """
    Recursively truncates strings and limits list sizes for logging purposes.
    Returns a new object, leaving the original data intact.
    """
    # 1. Handle Dictionaries
    if isinstance(obj, dict):
        return {
            k: truncate_log_payload(v, max_str_len, max_list_len)
            for k, v in obj.items()
        }

    # 2. Handle Lists
    if isinstance(obj, list):
        if len(obj) > max_list_len:
            # Process the allowed items recursively
            head = [
                truncate_log_payload(x, max_str_len, max_list_len)
                for x in obj[:max_list_len]
            ]
            # Add a placeholder for the rest
            head.append(f"<... {len(obj) - max_list_len} more items ...>")
            return head
        return [truncate_log_payload(x, max_str_len, max_list_len) for x in obj]

    # 3. Handle Strings
    if isinstance(obj, str):
        if len(obj) > max_str_len:
            # Keep first N chars and add ellipsis
            return obj[:max_str_len] + "..."
        return obj

    # 4. Return everything else (int, float, None, bool) as-is
    return obj
