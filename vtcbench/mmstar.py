import random
from io import BytesIO

DATASET = "Lin-Chen/MMStar"
REVISION = "bc98d668301da7b14f648724866e57302778ab27"


def samples(path, limit, seed):
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path)
    indices = list(range(len(table)))
    random.Random(seed).shuffle(indices)
    for i in indices[:limit]:
        row = table.slice(i, 1).to_pylist()[0]
        image = Image.open(BytesIO(row.pop("image"))).convert("RGB")
        question = row["question"].strip().replace(" Please answer yes or no.", "")
        prompt = (
            question
            + "\nAnswer with the option's letter from the given choices directly"
        )
        yield row, image, prompt


def correct(prediction, answer):
    # MMStar exact_match from external/DART/lmms-eval/lmms_eval/tasks/mmstar.
    text = prediction.lower().strip().replace("\n", " ")
    answer = answer.lower().strip()
    return bool(answer) and text.startswith(
        tuple(prefix + answer for prefix in ("", "(", "option ", "the answer is "))
    )
