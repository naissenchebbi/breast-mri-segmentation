"""Cliquer sur les images à garder.

Clic : choisir / retirer     n : page suivante     p : page précédente
s : patient suivant          b : patient précédent     q : enregistrer et quitter
"""
import csv
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

INPUT_DIR = Path("data/raw_images/ACR5")
OUTPUT_DIR = Path("data/selection")
CHOIX = OUTPUT_DIR / "choix.csv"
DOSSIER = OUTPUT_DIR / "choisies"
TOTAL = 100
L, H, BANDE, LIGNES = 160, 220, 20, 3   # réduire L et H si l'écran est petit
PATTERN = re.compile(r"^ACR5_(\d+)_W(\d+)_(\d+)$", re.IGNORECASE)


def main():
    patients = defaultdict(dict)
    for p in INPUT_DIR.rglob("*"):
        m = PATTERN.match(p.stem)
        if m and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            patients[int(m[1])][(int(m[3]), int(m[2]))] = p
    if not patients:
        raise SystemExit("Aucune image trouvée : vérifiez INPUT_DIR.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    choisies = set()
    if CHOIX.exists():
        with open(CHOIX, encoding="utf-8-sig") as f:
            choisies = {r["filename"] for r in csv.DictReader(f, delimiter=";")}

    ids = sorted(patients)
    tous = {p.name: (pat, p) for pat, d in patients.items() for p in d.values()}
    etat = {"i": 0, "page": 0, "cases": []}

    def enregistrer():
        with open(CHOIX, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["filename", "patient"])
            w.writerows([n, tous[n][0]] for n in sorted(choisies) if n in tous)

    def clic(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x0, y0, nom in etat["cases"]:
            if x0 <= x < x0 + L and y0 <= y < y0 + H:
                if nom in choisies:
                    choisies.remove(nom)
                elif len(choisies) < TOTAL:
                    choisies.add(nom)
                enregistrer()

    cv2.namedWindow("Choix")
    cv2.setMouseCallback("Choix", clic)

    while True:
        patient = ids[etat["i"]]
        images = patients[patient]
        coupes = sorted({c for c, _ in images})
        phases = sorted({f for _, f in images})
        pages = (len(coupes) + LIGNES - 1) // LIGNES
        etat["page"] %= pages
        ecran = np.zeros((30 + LIGNES * (H + BANDE), len(phases) * L, 3), np.uint8)
        etat["cases"] = []
        debut = etat["page"] * LIGNES
        for ligne, coupe in enumerate(coupes[debut:debut + LIGNES]):
            for col, phase in enumerate(phases):
                path = images.get((coupe, phase))
                image = cv2.imread(str(path)) if path else None
                if image is None:
                    continue
                x, y = col * L, 30 + ligne * (H + BANDE)
                ecran[y:y + H, x:x + L] = cv2.resize(image, (L, H))
                if path.name in choisies:
                    cv2.rectangle(ecran, (x + 2, y + 2), (x + L - 3, y + H - 3), (0, 255, 0), 3)
                cv2.putText(ecran, f"coupe {coupe} W{phase}", (x + 4, y + H + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                etat["cases"].append((x, y, path.name))
        du_patient = sum(1 for n in choisies if n in tous and tous[n][0] == patient)
        cv2.putText(ecran, f"Patient {patient} : {du_patient} | Total {len(choisies)}/{TOTAL} "
                    f"| page {etat['page'] + 1}/{pages}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow("Choix", ecran)

        touche = cv2.waitKey(30) & 0xFF
        if touche == ord("q") or cv2.getWindowProperty("Choix", cv2.WND_PROP_VISIBLE) < 1:
            break
        if touche in (ord("n"), ord("p")):
            etat["page"] += 1 if touche == ord("n") else -1
        if touche in (ord("s"), ord("b")):
            etat["i"] = (etat["i"] + (1 if touche == ord("s") else -1)) % len(ids)
            etat["page"] = 0

    cv2.destroyAllWindows()
    enregistrer()
    if DOSSIER.exists():
        shutil.rmtree(DOSSIER)
    for nom in choisies:
        if nom in tous:
            patient, path = tous[nom]
            cible = DOSSIER / f"Patient_{patient}"
            cible.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, cible / nom)
    print(f"{len(choisies)} images copiées dans {DOSSIER}")


if __name__ == "__main__":
    main()