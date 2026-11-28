"""Generate synthetic Hermit demonstrations with group-level provenance."""
import itertools
import json
import sys

ITEMS = [
    ("alinear la lámpara", "align the lamp"), ("medir la repisa", "measure the shelf"),
    ("regar el helecho", "water the fern"), ("doblar la lona", "fold the tarp"),
    ("limpiar el pincel", "clean the brush"), ("ordenar las semillas", "sort the seeds"),
    ("revisar la bisagra", "check the hinge"), ("cambiar el filtro", "replace the filter"),
    ("marcar la caja", "label the box"), ("pulir el marco", "polish the frame"),
    ("probar el timbre", "test the doorbell"), ("lavar la taza", "wash the mug"),
]
ES = [
    "Avisame el {day} de febrero de 2027 a las {hour:02d}:{minute:02d} para {task}.",
    "Poné un recordatorio para {task}, el {day} de febrero de 2027 a las {hour:02d}:{minute:02d}.",
    "El {day} de febrero de 2027 a las {hour:02d}:{minute:02d}, recordame que tengo que {task}.",
]
EN = [
    "Remind me to {task} on February {day}, 2027 at {hour:02d}:{minute:02d}.",
    "Set an alert for {hour:02d}:{minute:02d} on February {day}, 2027 to {task}.",
    "I need to {task} at {hour:02d}:{minute:02d} on February {day}, 2027. Remind me.",
]

def demonstrations():
    for i, pair in enumerate(ITEMS):
        for offset, minute in itertools.product(range(3), (0, 20, 45)):
            day, hour = 4 + i + offset, 9 + offset
            timestamp = f"2027-02-{day:02d}T{hour:02d}:{minute:02d}:00"
            group = f"reminders:item-{i}"
            for locale, task, patterns in zip(("es", "en"), pair, (ES, EN)):
                for pattern in patterns:
                    yield {
                        "group": group, "language": locale, "choice": "remind",
                        "input": pattern.format(task=task, day=day, hour=hour, minute=minute),
                        "arguments": {"text": task, "at": timestamp},
                    }
                ask = f"¿A qué hora quieres que te recuerde {task}?" if locale == "es" else f"What time should I remind you to {task}?"
                if offset == minute == 0:
                    yield {
                        "group": group, "language": locale, "choice": "ask_user",
                        "input": f"Recordame que tengo que {task} algún día." if locale == "es" else f"Remind me to {task} sometime.",
                        "answer": ask,
                    }

if __name__ == "__main__":
    for example in demonstrations():
        sys.stdout.write(json.dumps(example, ensure_ascii=True) + "\n")
