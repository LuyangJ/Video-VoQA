from typing import Dict, List, Tuple


def build_choices(options: List[str]) -> Tuple[List[str], Dict[str, str], List[str]]:
    all_choices = []
    index2ans = {}
    normalized = []
    for idx, opt in enumerate(options):
        opt = opt.strip()
        letter = None
        text = opt
        if opt.startswith("(") and ")" in opt:
            letter = opt[1]
            text = opt.split(")", 1)[1].strip()
        elif len(opt) >= 2 and opt[1] == ".":
            letter = opt[0]
            text = opt.split(".", 1)[1].strip()
        if not letter:
            letter = chr(ord("A") + idx)
        all_choices.append(letter)
        index2ans[letter] = text
        normalized.append(f"({letter}) {text}")
    return all_choices, index2ans, normalized


def parse_multi_choice_response(response: str, all_choices: List[str], index2ans: Dict[str, str]) -> str:
    response = response.strip()
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    if len(response) == 0:
        return all_choices[0]
    if response[0] in all_choices:
        return response[0]
    response = " " + response + " "

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:
            if f" {choice} " in response:
                candidates.append(choice)

    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        return all_choices[0]
    if len(candidates) == 1:
        return candidates[0]

    start_indexes = []
    if index_ans:
        if ans_with_brack:
            for can in candidates:
                start_indexes.append(response.rfind(f"({can})"))
        else:
            for can in candidates:
                start_indexes.append(response.rfind(f" {can} "))
    else:
        for can in candidates:
            start_indexes.append(response.lower().rfind(index2ans[can].lower()))

    return candidates[int(max(range(len(start_indexes)), key=lambda i: start_indexes[i]))]
