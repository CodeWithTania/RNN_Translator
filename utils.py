def load_data(path, num_samples=10000):
    input_texts = []
    target_texts = []
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.read().split('\n')
    for line in lines[: min(num_samples, len(lines) - 1)]:
        parts = line.split('\t')
        if len(parts) >= 2:
            eng_text = parts[0].lower().strip()
            # Sirf Hindi ke liye tokens
            hin_text = 'starttoken ' + parts[1].strip() + ' endtoken'
            input_texts.append(eng_text)
            target_texts.append(hin_text)
    return input_texts, target_texts